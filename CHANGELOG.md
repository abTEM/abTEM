# Changelog

The changes of each release, newest first. The changes of the next release go under a
heading `## Upcoming: <version>`, which is renamed to the version when it is released.

## Upcoming: 1.1.0

The `dev` branch is at version `1.1.0`. The entries below are merged into `dev` but not yet released.

Fixes that were also released in 1.0.11 are listed under that version as well.

Features:

- `CrystalPotential(..., mixing="phase_scramble")` combines all frozen-phonon configurations of the unit in every slice,
  as the sum of their transmission functions with independent random phases divided by their number (B.G. Mendis,
  Microsc. Microanal. 29 (2023) 1111), so that a single pass samples all frozen-phonon pathways and a small pool gives a
  smooth thermal diffuse background; the default `mixing="random"` draws one configuration per lateral tile as before.
  The pool is the unit's own (it is not enlarged to the number of lateral tiles), a unit without frozen phonons is not
  mixed, and a unit known to be displaced along the beam warns at construction. The mixed slices are transmission
  functions, so `generate_slices` takes the `energy` for them, which the Fourier multislice passes; the multislice
  rescales every wave function to its incident intensity after each slice, since a mixed transmission function is not
  unitary, so the intensity a static potential loses is kept as well; with emulated double precision on Metal this
  multislice runs on the host. `build()`, iteration and `generate_chunked_slices` of a mixed crystal, the scattering
  matrix, the core-loss multislice and `RealSpaceMultislice` raise `NotImplementedError` for it, also when a lazy run
  is set up ([PR #703](https://github.com/abTEM/abTEM/pull/703))
- Double precision on Apple Metal: the device `mps` with `precision: float64` (it was refused before) keeps
  the data as float64 on the host and runs the Fourier multislice (also the core-loss one), the
  infinite-projection potential and the large host FFTs on the GPU in double-float arithmetic (pairs of
  float32, ~1e-14 relative accuracy), up to ~16x faster than float64 on the CPU. What the GPU cannot do
  (real-space multislice, a grid side with a prime factor above 7) runs on the host in the same float64,
  with a `SlowFFTSizeWarning`; `torch.emulate-float64` asks for the same with the device `cpu`. A
  `SlowFFTSizeWarning` also says when a grid is markedly slow on Metal, whose FFT runs powers of two 2-4x
  faster per pixel, and which grid would be faster; the automatic grids stay the same on every device.
  The test suite now runs its double-precision tests on Metal at the same tolerances as elsewhere
  ([PR #620](https://github.com/abTEM/abTEM/pull/620))
- Bloch waves on a Mac in double precision: `bloch.solver: auto` takes the band solver (see `solver='band'`) over the
  eigendecomposition of the structure matrix from 500 beams for float64 matrices on macOS (other platforms keep the
  eigendecomposition). On the host the band reduction now runs on the lower triangle only, through the Hermitian
  matrix product and rank-2k update of the BLAS that SciPy is built with (called with a leading dimension, so nothing is
  copied), and the Chebyshev recurrence is a compiled kernel, with a bandwidth of 32 instead of 128. A quartz rotation
  series of 1000 Å took 0.23 s a frame at 1299 beams instead of 0.69 s, 0.79 s instead of 3.5 s at 2195 beams and
  2.1 s instead of 11.3 s at 3233 beams on an Apple M2 (against `zheevr`, see the fix above), with intensities
  within 1e-12 of the eigendecomposition. With
  `device: mps` and `precision: float64` (or `torch.emulate-float64`) the matrix of 3000 beams or more is reduced on the
  GPU instead, by double-float matrix products (a lean multiply-add, 160 GFLOP/s on the M2, with the panels and block
  reflectors in float64 on the host) and the recurrence runs on the GPU for 1600 beams or more: 1.1 to 1.3x faster than
  the host band solver from 3000 to 9000 beams (33 against 42 s at 9009), with intensities within 3e-12 (100 Å) to
  4e-11 (2000 Å) of the eigendecomposition at 1299 beams, against 5e-14 to 6e-13 on the host
  ([PR #700](https://github.com/abTEM/abTEM/pull/700), [PR #702](https://github.com/abTEM/abTEM/pull/702))
- `CrystalPotential(..., correct_surfaces=...)` calculates the slices at the entrance and exit surfaces of the crystal
  as they are in a slab, by default for a unit with a finite projection. Without it the crystal is a periodic stack,
  whose first and last slices hold the finite-projection potential of the images of the unit beyond the surfaces
  (atoms a slab does not have; with an atomic plane on the slice boundary the last slice differed from a slab's by as
  much as its largest slice potential) and miss the tails of the potential of the surface atoms beyond them. With it,
  the slices within the integration cutoff of a surface are calculated without the images, and the tails beyond the
  surface are added to the slice next to it, which conserves the projected potential of the slab; the slices equal
  those of a slab with vacuum, with the vacuum slices added to the adjacent ones. The crystal itself is unchanged: its
  slices, `box`, `thickness` and `exit_planes` are as without, so nothing shifts and the exit wave is not propagated
  further. The tails are at the depth of the outermost slice rather than their own, so the error falls with thinner
  slices and with the distance of the atoms from the entrance and exit plane of the unit. For Si at 100 kV, the
  diffraction intensity of a plane wave is closer to that of the slab than that of the periodic stack by a factor 2.9
  for atoms on the plane and 7 at 0.3 Å from it on four slices per unit (5.6 and 14 on eight), and the ADF at the
  columns of a 20 mrad probe (50-100 mrad) is within 0.4 % of the slab's from 0.3 Å on. For atoms on the plane the
  correction is poor: the ADF at their columns is too high by 12 % for Si on four slices per unit (5 % on eight) and
  by 10 % and 38 % for Au on quarter-lattice and half-lattice slices, against 28-37 % too low for the periodic stack
  of Si, so a warning is given for atoms of the unit within 0.3 Å of the plane, which suggests centering them in the
  cell with `atoms.center(axis=2)`. **Behaviour change:** the first and last slices of a `CrystalPotential` of a
  finite-projection unit differ from those of the periodic stack; pass `correct_surfaces=False` for the previous
  ones. A `CrystalPotential` that stacks a unit along z raises if a `CrystalPotential` at any depth of its units
  corrects its surfaces (pass `correct_surfaces=False` to it); a built
  crystal (a `PotentialArray` from `build()`) is a slab with no flag to check, and must not be stacked along z. An
  infinite projection has no surfaces to correct, and a unit that is not a `Potential` is left as it is
  ([PR #648](https://github.com/abTEM/abTEM/pull/648))
- Energy ensemble support across the codebase: `PlaneWave`, `Probe`, `SMatrix`, `BlochWaves` and `CTF`
  accept a list of energies, and the resulting `EnergyAxis` propagates through indexing, angular sampling,
  unit conversion and diffraction-spot indexing ([PR #257](https://github.com/abTEM/abTEM/pull/257))
    - Bloch-wave rotation ensembles: `BlochWaves(..., energy=[...]).rotate(axis, angles)` with a
      distribution of angles computes every energy. Diffraction patterns and exit waves get an `EnergyAxis`
      after the rotation axes, the axis order of a multislice rotation series, and each energy and
      orientation keeps its own beams within the union beam set
      ([PR #521](https://github.com/abTEM/abTEM/pull/521))
- C-PRISM: `SMatrix(upsample=True)` reduces every probe from the complete plane-wave expansion of the
  aperture, so the interpolation factor only sets the number of multislice runs. Adds
  `CompressedSMatrixArray` and `GridScan.commensurate` ([PR #318](https://github.com/abTEM/abTEM/pull/318))
- Phonon-loss (thermal diffuse scattering) energy-loss workflow: `EnergyResolvedAtomsEnsemble`,
  `phonon_loss_diffraction_patterns`, `momentum_resolved_spectrum` and `MomentumResolvedSpectrum`,
  the `SpectralAnnularDetector` and `SpectralSlitDetector`, and detailed-balance thermal weighting that
  splits the classical TDS signal into loss and gain sides
  ([PR #324](https://github.com/abTEM/abTEM/pull/324), [PR #351](https://github.com/abTEM/abTEM/pull/351))
- `elastic_diffuse_diffraction_patterns` (also a `Waves` method) forms the total, elastic and diffuse
  intensity of any exit waves with a frozen-phonon axis, keeping every other ensemble axis. It has
  `unbiased=True` for the $(N - 1)/N$ bias of the diffuse part and `reduction_dtype="float64"` for diffuse
  signals much weaker than the total. `phonon_loss_diffraction_patterns` now builds on it and gains the
  same options. Its keyword `component` becomes `components`, and the components `"incoherent"`,
  `"coherent"` and `"tds"` become `"total"`, `"elastic"` and `"diffuse"`; the old names raise a
  `ValueError` naming the new one. `"all"` stacks `("total", "elastic", "diffuse")`, a tuple or list of names
  stacks them in the order given, and the metadata key `phonon_loss_component` becomes
  `frozen_phonon_component`. The loss/gain unfolding refuses a bool, negative or non-finite `temperature`;
  at zero the whole signal is on the loss side. `momentum_resolved_spectrum` takes the diffuse component from a
  stacked result and raises a `ValueError` for the total or elastic component, which contain the Bragg
  intensity ([PR #484](https://github.com/abTEM/abTEM/pull/484))
- Linear-scaling PRISM-EELS for core-loss simulations: `SMatrix.transition_potential_scan`, with
  single- and double-channel scattering and an optional windowed inelastic crop
  ([PR #289](https://github.com/abTEM/abTEM/pull/289))
    - BiP-PRISM beam partitioning for PRISM-EELS: `transition_potential_scan(reduction="beam_basis")`
      uses a dual-scattering-matrix driver. `partitions_s1` and `partitions_s2` build `S1` and `S2` on
      sparse hex-ring parent beams and reconstruct the full beam set at each atom by natural-neighbor
      interpolation. `collection_angle` limits `S2` to the detector disk, and `focal_backprop` is an
      optional accuracy lever for `S1`. Options that would have no effect raise a `ValueError`
      ([PR #338](https://github.com/abTEM/abTEM/pull/338))
- In addition to the Gaussian (G) distribution, now also implemented Lorentzian (L), Voigtian (convolution L * G) and
  pseudo-Voigtian (L + G) source-size distributions and filters ([PR #270](https://github.com/abTEM/abTEM/pull/270))
- The exact free-space propagator is now the default for Fourier multislice,
  `FourierMultislice(order="exact")`, replacing the paraxial approximation. Spatial frequencies beyond
  `k > 1 / lambda` are treated as evanescent rather than propagating; the paraxial propagator remains
  available as `order=1` ([PR #298](https://github.com/abTEM/abTEM/pull/298))
- Magnetic potentials and fields from collinear GPAW calculations: `gpaw_magnetic_fields` builds the
  electrostatic potential, vector potential and magnetic field from the same calculator(s) in one call,
  returning a `GPAWMagneticFields` bundle with `.tile()`, `.combined_potential()` and `.show()`;
  `rotate_field` now defaults to `"auto"` ([PR #326](https://github.com/abTEM/abTEM/pull/326))
- `GPAWParametrization` is now usable: it fits a Lobato-form IAM potential to the X-ray scattering factor
  of an all-electron GPAW calculation, with working ionization support and a regularized fit
  ([PR #329](https://github.com/abTEM/abTEM/pull/329))
- `Potential` chooses its grid and slices commensurate with the atoms, so translation-equivalent atoms
  discretize identically, preferring FFT-fast grid sizes wherever that is compatible with commensurability
  ([PR #274](https://github.com/abTEM/abTEM/pull/274), [PR #347](https://github.com/abTEM/abTEM/pull/347))
    - **Behaviour change:** `sampling` and `slice_thickness` are the largest sampling and slice thickness to
      accept, as before, but the grid is now the coarsest one commensurate with the atom planes that meets the
      sampling, and each atomic plane lies inside its own slice, so a slice limit does not cut an atom (which
      would split it between two slices and bias `projection="finite"`); the one exception is a plane on a cell face, which the face cuts, so the
      faces are slice limits that can fall on an atom. Planes on a lattice along z, as in a crystal, get equal slices: as many
      lattice steps as fit the thickness, or the step divided into the fewest equal parts that fit when it is
      wider, with the limits half a step off the lattice; only the two slices at the faces differ, so the
      Fresnel propagator is computed about three times, not once per slice. Other planes get limits midway
      between them, and a gap wider than the thickness a slice centred on each plane and empty slices between.
      This also applies to an explicit numeric
      `sampling` and `slice_thickness`, which results of an existing script depend on: `Potential(si * (3, 3, 2),
      sampling=0.05, slice_thickness=1.0)` (cubic Si) has 336 × 336 grid points instead of 326 × 326, and 17
      slices (0.34 and 0.68 Å) instead of 11 of 0.987 Å, so a multislice simulation does up to about twice
      as many slices (Si at 1.3 to 1.35 Å: 1.8 to 1.9 times dev's, and 2.0 to 2.4 times the multislice time) where
      the planes are further apart than the thickness. Use `gpts` and `num_slices` to set
      the discretization explicitly; `commensurate=False` restores the plain grid and uniform slices
    - Neither is ever coarser than requested. A commensurate grid that would need more than 15 % more grid
      points than the plain grid along an axis (atom planes about as fine as the sampling) gives way to the
      plain grid. Axes along which the atoms are not periodic (`pbc`, read along the axes of the potential, so
      also for `plane="xz"`), and an `AtomsEnsemble` of several configurations, get the plain grid and uniform
      slices. Atoms passed one at a time, such as the snapshots of a trajectory, each get their own grid and
      slicing (use `FrozenPhonons`, an `AtomsEnsemble`, or `gpts` and `num_slices`), and `Potential` and
      `GPAWPotential` can give a different number of slices for the same `slice_thickness`, which fails when
      they are combined: pass `slice_thickness=potential.slice_thickness` to the `GPAWPotential`
    - The grid of a `Potential` is a grid abTEM derives itself, so it is rounded up to a fast FFT length in
      `grid.round-to-fast-fft: auto` (the default) also when a numeric `sampling` is given, and also for
      atoms that are not periodic (a molecule's 246 × 260 grid becomes 250 × 270); `commensurate=False` leaves it
      as `Grid` derives it
    - The defaults are the configuration keys `potential.sampling` ($0.05 \ \mathrm{Å}$) and
      `potential.slice-thickness` ($1 \ \mathrm{Å}$); a default grid yields to a `gpts` or `sampling` of the
      waves it is matched to
    - New `num_slices`, which divides the height into that many equal slices, for exact control of the
      slicing as `gpts` gives of the grid
    - `MagneticField` and `VectorPotential` take the same arguments and choose the same grid and slices as a
      `Potential` of the same atoms
    - New `grid.round-to-fast-fft` config key (`'auto'`/`True`/`False`), `Grid.round_to_fast_fft()`, and
      `is_fast_fft_size`/`next_fast_fft_size` helpers in `abtem.core.fft`
- Significant improvements on simulating large potentials on GPU, alongside minor performance improvements
  ([PR #269](https://github.com/abTEM/abTEM/pull/269))
    - The potential is now built in chunks of contiguous slices instead of all at once, keeping peak VRAM
      bounded; new config key `potential.slice-chunk-size` (default `"auto"`)
    - Opt-in multi-GPU via the new config key `dask.multi-gpu` (requires `dask-cuda`)
    - `cupy.fft-cache-size`'s previous `0 MB` default silently disabled the cuFFT plan cache; changed to
      `-1` (unlimited) here, then to the device-relative `auto` default below once unbounded retention
      turned out to cost tens of GB on FFT-unfriendly grids
- `FresnelPropagator` is renamed `FreeSpacePropagator`, since its default exact order is the angular spectrum
  method, not the Fresnel approximation ([discussion #683](https://github.com/abTEM/abTEM/discussions/683));
  `_fresnel_propagator_array` and its tilted variants are renamed to match. The old names still work for one
  release, with a `FutureWarning`. A `FreeSpacePropagator` pickled with this version does not unpickle with an
  earlier one, as on a dask worker of an older abTEM ([PR #725](https://github.com/abTEM/abTEM/pull/725))
- **Bloch waves default to the non-paraxial wave equation, `use_wave_eq="exact"`**, the counterpart of the
  default exact multislice propagator, `FourierMultislice(order="exact")`
  ([PR #447](https://github.com/abTEM/abTEM/pull/447), [PR #448](https://github.com/abTEM/abTEM/pull/448)).
  `use_wave_eq=True` remains the paraxial counterpart of `order=1`, and `use_wave_eq=False` the standard
  (textbook) Bloch-wave equation, which was the default before
    - **Results computed with default arguments change.** For Si with `sg_max=0.5`, the R factor between the
      old and new defaults stays below 1 % at 100–300 keV, but reaches 5 % at 20 keV on zone axis and 24 %
      at 20 keV, 1000 Å thick and 7° off zone axis. Passing `use_wave_eq=False` does not restore the old
      numbers exactly, because of the metric fix under Bugfixes
    - `get_kinematical_diffraction_pattern` weights each reflection with the excitation error of the selected
      form, so kinematical patterns also change slightly off zone axis. Beam selection (`sg_max`) and
      diffraction-spot indexing keep the Ewald-sphere excitation error
    - With `"exact"`, beams with $\lambda |g_\perp| \geq 1$ cannot propagate; `BlochWaves` excludes them with
      a warning. This happens only at low energies with a large `g_max` (it needs
      $|g| \approx \sqrt{2}/\lambda$, about $3.6 \ \mathrm{Å^{-1}}$ at 1 keV)
- `BlochWaves.calculate_scattering_matrix(z, lazy=True)` returns a dask array; the method also no longer
  fails on GPU ([PR #448](https://github.com/abTEM/abTEM/pull/448))
- Bloch waves follow the `precision` setting like the rest of abTEM, so the default is now single
  precision; set `precision="float64"` for the previous double-precision results ([PR #449](https://github.com/abTEM/abTEM/pull/449)).
  Single precision is accurate to about $2 \times 10^{-4}$ relative for beams down to $10^{-3}$ of the
  strongest, even at 10–20 kÅ, and any single-precision Bloch-wave propagation emits a
  `BlochWavePrecisionWarning` recommending a double-precision check. The scattering matrix
  (`calculate_scattering_matrix`) is always exponentiated in double precision internally, as scaling and
  squaring breaks down in single precision for realistic beam counts
- Multi-energy `BlochWaves`: `excitation_errors()` returns one row per energy over the union beam set,
  `get_kinematical_diffraction_pattern()` returns patterns with an `EnergyAxis`, and the new
  `select_energy(energy)` returns the single-energy Bloch waves; `calculate_structure_matrix` and
  `calculate_scattering_matrix` still need a single energy and point to it ([PR #456](https://github.com/abTEM/abTEM/pull/456))
- Convergent-beam electron diffraction from Bloch waves: `BlochWaves.calculate_cbed_patterns` solves each
  plane wave of a probe and places its beams on the probe's grid. Without a scan it gives the
  position-averaged (PACBED) pattern; with one, the plane waves add coherently at each position, so
  overlapping discs interfere. Aberration, aperture and tilt series (precession included) and energy
  ensembles are supported, and the calculation is lazy. `BlochwaveEnsemble` takes a fixed
  `orientation_matrix` ([PR #254](https://github.com/abTEM/abTEM/pull/254))
- The GPU test runner `tools/gpu/run_gpu_tests.sh` has `ABTEM_CI_OFFLINE=1`, which tests the managed clone as it is,
  without clone, fetch or reset, and installs from uv's cache only, for compute nodes without internet access. On ROCm
  it runs one pytest process per test file, reports the passed and the failed or errored tests, detects aborts and
  fails when no test passed. `ABTEM_CI_DESELECT` takes a pytest `-k` expression of tests to leave out of the sweep, and
  the `status.tsv` summary names it. The recorded commit gets a `-dirty` suffix when tracked files differ from `HEAD`
  ([PR #708](https://github.com/abTEM/abTEM/pull/708))
- `EBSD`, `EBSDReferencePattern` and `EBSDDetectorPattern` take `algorithm=FourierMultislice(order=...)`, exact by
  default. The reciprocity waves are tilted `Waves` propagated by `FreeSpacePropagator` rather than by a kernel of
  their own; at the exact order the evanescent components of steep directions now decay instead of being dropped,
  which moves those directions by up to 0.2 %. `FreeSpacePropagator(paraxial_tilt="expansion")`, which EBSD uses,
  applies orders 1 and 2 to a tilted beam as a whole, as to a beam whose tilt is in the wave function, so that the
  error falls with the order; the default `"translation"` moves the beam by `tan(theta)` per unit depth, as before.
  The propagator's cache now tells the orders apart, and a tilt series builds its exact kernel 64 tilts at a time
  ([PR #726](https://github.com/abTEM/abTEM/pull/726))
- Electron channelling patterns (ECP). `ECP` is the calculation of `EBSD` read the other way round: the wave is the
  incident beam, at the beam energy, and every atom is collected alike, so the ECP along `b` equals the EBSD of the
  electrons leaving along `-b`. The two share `BaseBackscatterYield`. `ECPGeometry` lays out the beam directions as
  EMsoft's EMECP does (`thetac`, `npix`, even in the tangent of the angle), each the direction the beam arrives from:
  the beam travels into the sample, as in `EBSDDetectorPattern`, and an ECP pattern from `d` equals the EBSD pattern
  leaving along `d` at the beam energy, as EMsoft's ECP and EBSD master patterns do. `ECPPattern` calculates one
  orientation's pattern directly and `ECPReferencePattern` the pattern over the hemisphere, as `EBSDDetectorPattern`
  and `EBSDReferencePattern` do for EBSD, with which they share `BaseOrientationPattern` and `BaseReferencePattern`.
  `SphericalPattern.project` takes an `ECPGeometry` for an ECP pattern and gives `ECPPatternImages`; `to_emsoft` writes
  an ECP pattern as EMsoft's ECP master pattern, which EMECP reads with its own Monte Carlo background, and
  `SphericalPattern.from_emsoft` reads EMsoft's EBSD and ECP master patterns. Every pattern records
  `metadata["technique"]` ([PR #727](https://github.com/abTEM/abTEM/pull/727))
- Electron channelling contrast images (ECCI). `ECCI(potential).scan(probe, scan)` gives the backscattered yield of a
  `Probe` at each scan position: the ECP calculation with the probe in place of the plane waves, its `tilt` setting the
  channelling condition. Like abTEM's detectors, a grid scan gives `Images`, a line scan `RealSpaceLineProfiles` and
  positions a `MeasurementsEnsemble`, after the probe's own ensemble axes; as in `Probe.scan`, those marked for
  averaging, such as a defocus spread, are averaged. The yield is relative to the same probe in a
  specimen that does not scatter, a local reference that atoms out of the probe's reach, such as the edges of a window
  cut from a larger model, do not change. In a perfect crystal, averaged over the probe positions, it is the ECP of the
  probe's cone, weighted by the aperture. The loop that collects the emission is shared with `EBSD` and `ECP`
  ([PR #727](https://github.com/abTEM/abTEM/pull/727))
- From a review of `abtem.ebsd`:
  - `EBSDGeometry`'s `pattern_center` and `azimuthal_angle` follow EMsoft 5's `GenerateEBSDDetector`. `xpc` had
    EMsoft 4's sign (5.5° off for `xpc = 11`) and `omega` the opposite sign; kikuchipy's `azimuthal` is `-omega`.
  - The pattern builders' slabs use the infinite projection. With the finite one, part of each atom acted a slice
    early and focused the wave onto its own nucleus, so the yield rose as the slices thinned (27% for Cu from 1 to
    0.125 Å); now it converges, to 0.3% at 1 Å for thermally displaced atoms, and the slabs build about twice as fast.
  - The emission reads `|ψ|²` at the nuclei over the whole grid, with exact phases, rather than through the waves'
    antialias aperture, which cut its peak (5% low along [001] in static Cu) and could make it negative; the yields
    now agree with `ψ` evaluated at each atom to 0.1%.
  - `depth_bins` with a decaying `depth_weight` no longer returns 0 in the deep bins, and `rotated_slab` keeps the
    atoms on one of two opposite faces of a commensurate cut, and warns when the slab reaches beyond its block.
  - `EBSD(...).build()` and `ECP(...).build()` give a `SphericalPattern` at the directions of a reference pattern,
    away from the sample, so that projecting it no longer gives the inversion image.
  - `EBSDDetectorPattern.scan` takes the probe's positions, tilt and aberrations in the sample's frame (x along the
    tilt axis, y down the slope), which turned with the crystal before; `rotated_slab` takes an `x_axis`.
  - `SphericalPattern` can be indexed and averaged with `reduce_ensemble`, and `to_emsoft` writes every bin of an
    EBSD pattern's backscatter-energy axis; `bin` takes a `hemisphere`, `interpolate_directions` normalizes its
    directions, and reference images span `[-1, 1]`.
  - The engines warn of directions more than 15° from the slab's axis, whose contrast the projected potential
    leaves too weak (by a quarter at 35°), and the docstrings of `potential_sampling` and `slice_thickness` say
    what converges for static and thermally displaced atoms

Performance:

- Multislice of an ensemble of atoms (such as a 3DED rotation series) no longer repeats host work for
  every chunk or exit plane, and its potential needs fewer FFTs
    - The atoms of an ensemble are sliced once per call of `generate_chunked_slices` instead of once per
      chunk
    - `Waves.window` keeps its taper, and the power gain of a window is computed once, instead of both
      building an `n x n` array on the host at every exit plane
    - `ScatteringFactorProjectionIntegrals` builds its `sinc` once per grid instead of for every slice
      and element
    - The default (infinite) projection transforms the real slices of the potential with `rfft2` and
      `irfft2`, half the work and memory of the complex transforms, with `fft="numpy"`, on a GPU and
      with torch (CPU and Metal; the wrapper allocates the output, which avoids a PyTorch warning of
      the Metal kernels about resizing it);
      this one agrees with the complex transforms to rounding (half an epsilon of the largest value)
      and not bit for bit; the elements of a slice are summed as half spectra and transformed back once
    - Measured with `benchmarks/bench_real_fft_potential.py` on an Apple silicon laptop (Metal,
      single precision), the potential of the default projection builds 1.22x (1024 x 1024, 8 slices),
      1.31x (2048 x 2048, 8 slices), 1.62x (4096 x 4096, 16 slices) and 1.67x (2048 x 2048, 80 slices)
      faster with the real transforms
    - `Potential.generate_slices` no longer finds the elements of all the atoms at every chunk
    - Measured for one orientation of a py3DED run (160 x 160 x 1000 Å, sampling 0.02 Å, slices of
      0.4 Å, an 8000 x 8000 grid, 251 exit planes) on a 24 GB RTX 4090 in single precision: monoclinic
      ZrO2 takes 91.1 s instead of 199.6 s (2.19x) and kyanite 104.5 s instead of 253.0 s (2.42x). The
      patterns of the first three changes are bit-identical; with the real transforms they differ
      from the old ones by 4e-6 of the largest value, about a tenth of the error of the single
      precision run itself against a double precision one (4.6e-5 and 8.9e-5), which they leave
      unchanged
    - Found by `benchmarks/bench_multislice_3ded_payload.py`, which splits one orientation of a py3DED
      multislice run into stages, and measured commit by commit with
      `benchmarks/bisect_multislice_gains.py`
- The projection integrator is shared by reference across ensemble members instead of being deep-copied
  (and re-uploaded to the GPU) for each ([PR #350](https://github.com/abTEM/abTEM/pull/350))
- Removed a redundant potential rebuild on every scan chunk ([PR #340](https://github.com/abTEM/abTEM/pull/340))
- `CrystalPotential` builds its unit once per simulation instead of once per ensemble member and lazy scan
  block, unless every member reseeds its own frozen-phonon pool; a list of three `.gpw` files with six members
  is read 3 times instead of 18 ([PR #524](https://github.com/abTEM/abTEM/pull/524))
- The automatic batch sizes of PRISM count the exit planes: the plane waves per chunk of `SMatrix.build`
  hold every exit plane within `dask.chunk-size`, and the positions per reduction batch of
  `SMatrixArray.reduce`, `SMatrix.reduce` and `SMatrix.scan` hold the reduced waves of every exit plane
  and ensemble member. The peak memory of an eager scan with 9 exit planes on a 128 x 128 grid falls from
  9.2 GB to 1.3 GB; an integer `max_batch*`, and a potential with one exit plane and no ensemble, are
  batched as before. Where a batch changes, values move by float32 rounding of the reduction only
  ([PR #563](https://github.com/abTEM/abTEM/pull/563))
- More automatic batch sizes stay within the configured chunk size. Where a batch changes, values move by
  float32 rounding of the reduction only; an integer `max_batch` or `max_batch_reduction` is batched as before
  ([PR #649](https://github.com/abTEM/abTEM/pull/649))
    - `Probe.multislice`, `Probe.scan`, `Probe.transition_potential_scan` and `PlaneWave.multislice` size the
      automatic `max_batch` for the output of a block, which holds one result per exit plane and detector for
      each of its waves: a block of exit waves or diffraction patterns was that many times larger than
      `dask.chunk-size` (18 times with 23 exit planes on a 128 x 128 grid). The batch is divided by the output
      of the block in units of one wave when that exceeds one wave: detectors whose outputs together exceed
      one wave per position also shrink the batch of a potential with a single exit plane, while for realistic
      grid sizes and plane counts integrating detectors such as `AnnularDetector` and
      `FlexibleAnnularDetector` are batched as before
    - The automatic `max_batch_reduction` of `SMatrixArray.reduce`, `SMatrix.reduce`, `SMatrix.scan` and
      `CompressedSMatrixArray.reduce` is sized with `dask.chunk-size-gpu` on a GPU, where it used
      `dask.chunk-size` on every device
    - The automatic `max_batch_reduction` of an interpolated PRISM reduction (a window smaller than the
      S-matrix grid) also counts the box that the batch is contracted over, which spans the batch and one
      window: the contracted array was 1.7 times the chunk size at `dask.chunk-size="1 MB"` and 5.8 times at
      `"16 MB"` in a 44 x 44 scan, and is now below the chunk size
- `BlochWaves.calculate_exit_waves` sums the plane-wave expansion as two matrix products, using that the
  beams are separable in x, y and z, instead of forming and reducing the (thickness, beam, x, y) array of
  plane waves. For 479 beams, 5 thicknesses and a 256 x 256 grid the synthesis takes 6 ms instead of
  256 ms, and its peak memory 19 MB instead of 5 GB; values agree to float64 rounding
  ([PR #630](https://github.com/abTEM/abTEM/pull/630))
- The Bloch-wave structure matrix is gathered on the device from the structure factors on a dense grid,
  instead of being looked up through pandas on the host from the (beams², 3) array of Miller index
  differences; on the GPU that lookup took two thirds of the time of a rotation series at 13,903 beams.
  The eigendecomposition reuses the structure matrix's memory where the backend allows (CuPy, and NumPy
  in double precision), and the beam amplitudes no longer form two more beams x beams arrays
  ([PR #635](https://github.com/abTEM/abTEM/pull/635))
    - A centrosymmetric crystal is solved as a real symmetric eigenproblem, that of the crystal moved
      to its inversion center, which halves the memory of the structure matrix and its eigenvectors
      and is faster to factorize; results agree with the complex solve to rounding.
      `StructureFactor(inversion_center="auto")` detects the center from the atoms, and
      `inversion_center=None` keeps the complex solve
    - Measured for one orientation of monoclinic ZrO2 (13,903 beams, float32) on a 24 GB RTX 4090:
      the structure matrix takes 0.08 s instead of 10 s and the eigendecomposition 2.8 s instead of
      5.7 s, with a peak of 3.9 GB instead of 9.3 GB (2.5 instead of 6 complex beams x beams
      matrices); the error against double precision is 2.6e-4 instead of 4.3e-4. Kyanite's 28,898
      beams, which ran out of memory, fit with a peak of 16.7 GB
- Bloch waves have a second solver, chosen by the configuration key `bloch.solver`: `"band"` reduces
  the structure matrix in place to band form with matrix products and expands the incident wave in
  Chebyshev polynomials of the band matrix, instead of diagonalizing it (`"eigh"`). The default `"auto"`
  uses it on a GPU when it is estimated to be faster, which is for thousands of beams; on the CPU, and
  for small or very thick crystals, the eigendecomposition is faster
  ([PR #642](https://github.com/abTEM/abTEM/pull/642))
    - Measured for one orientation on a 24 GB RTX 4090 in single precision, with thicknesses to 1000 Å:
      monoclinic ZrO2 (13,903 beams) takes 0.71 s instead of 2.90 s (real symmetric form) and 1.13 s
      instead of 5.77 s (complex), and kyanite (28,898 beams) 2.56 s instead of 24.3 s. The peak memory
      is a quarter (0.5-0.7 instead of 2.5 complex beams x beams matrices, 1.1-1.3 instead of 5.0), so
      kyanite's complex form fits (7.2 GB). The error against double precision is 4.8e-5, 9.4e-5 and
      9.7e-5 instead of 2.6e-4, 4.3e-4 and 1.3e-3: the eigendecomposition's grows with the number of
      beams
    - The expansion costs about 0.3 s per 1000 Å of the largest thickness on that GPU
    - A rotation series computes the structure factors once, not once per orientation or dask block
- **Behaviour change:** `OMP_NUM_THREADS` caps the threads of Numba's `parallel=True` kernels and of the
  interpolation pool of the finite-projection potential when `NUMBA_NUM_THREADS` is unset and
  `OMP_NUM_THREADS` is a positive integer, where 1.0.11 used every CPU usable by the process for Numba and
  every CPU of the machine for the interpolation pool
  ([PR #658](https://github.com/abTEM/abTEM/pull/658))
    - With `abtem` imported before `numba`, the cap is the size of Numba's whole thread pool, so it holds for
      every `parallel=True` kernel in the process, the application's own included, and the size of the
      interpolation pool. With `numba` imported first, Numba's pool and its configuration are unchanged and
      the cap applies to the interpolation pool and, set on the launching thread for the duration of each
      launch, to the real-space Laplacian stencil (`RealSpaceMultislice`) only. On a 24-CPU machine with
      `OMP_NUM_THREADS=1` and `abtem` imported first, 1.0.11 gave Numba and the interpolation pool 24 threads
      and both now have 1. `OMP_NUM_THREADS=1` is the default of many HPC schedulers and the value a dask
      nanny sets in its worker processes when the variable is unset, so these kernels then run on one
      thread. An explicit `NUMBA_NUM_THREADS` overrides the cap
    - The cap is at most the number of CPUs usable by the process (`os.sched_getaffinity`, else
      `os.cpu_count()`)
- **Behaviour change:** the interpolation pool of the finite-projection potential has `NUMBA_NUM_THREADS`
  threads when it is set and otherwise the cap above or, without one, Numba's default, the number of usable
  CPUs, where 1.0.11 used `os.cpu_count()` whatever the process may use: under `taskset -c 0-2` the pool has 3
  threads where it had 24 on a 24-CPU machine, and with `NUMBA_NUM_THREADS=5` it has 5 where it had 24.
  Potentials built with different interpolation thread counts differ in the last float32 bits: for a silicon
  cubic cell repeated 3 x 3 x 3 with `gpts=128` and finite projection, two processes with 24 and with 4
  interpolation threads differed by up to 4.3e-7 of the maximum
  ([PR #658](https://github.com/abTEM/abTEM/pull/658))
- An eager `SMatrix.build`, and so an eager `SMatrix.reduce` or `SMatrix.scan`, of a `CrystalPotential` whose
  members reseed their frozen-phonon pools (`seeds` or `num_frozen_phonons`) builds each member's pool once
  instead of once per plane-wave block: 3 members over 14 blocks build 3 pools instead of 42, and an eager
  `reduce` at a `dask.chunk-size` of 16 kB builds 3 instead of 165. The pool is held while the member is built and
  released when its build returns; values are unchanged
  ([PR #666](https://github.com/abTEM/abTEM/pull/666))

Dependencies:

- The `core-loss` extra is merged into a single `gpaw = ["hankel", "sympy"]` extra, and a new `all` extra
  installs every optional runtime dependency ([PR #329](https://github.com/abTEM/abTEM/pull/329))
- The `mps` extra requires torch 2.14 (was 2.4). On torch 2.10 to 2.13, Metal has no `linalg.eigh`, and an FFT over
  an axis before the last four (such as `gaussian_source_size` of a scan with a further ensemble axis) aborts the
  process. Selecting the `mps` device with an older torch already installed now raises a `RuntimeError` asking for
  an upgrade, instead of aborting later; upgrade with `pip install -U torch`
- New `cuda12` and `cuda13` extras install CuPy for NVIDIA GPUs together with the CUDA libraries as pip wheels, so
  only a recent enough NVIDIA driver is needed, no CUDA toolkit: `pip install abtem[cuda12]` gives
  `cupy-cuda12x[ctk]>=14.2.0`, and `pip install abtem[cuda13]` gives `cupy-cuda13x[ctk]>=14.2.0`. `cuda13` needs a
  driver that supports CUDA 13 (`nvidia-smi` shows the highest CUDA version the driver supports). Install only one of
  them; neither is part of `abtem[all]`. CuPy 14.2.0 is the first release that loads cuSOLVER from those wheels
  ([PR #717](https://github.com/abTEM/abTEM/pull/717))

Bugfixes:

- **Behaviour change:** `MagneticField` and `VectorPotential` interpolate their tabulated integrals between the
  0.1 Å table nodes along z instead of snapping each slice limit to the nearest node. A limit halfway between two
  nodes moved a whole node interval of the atom's integral between the neighbouring slices depending on one
  ulp, which moved the transverse components of the first slice near the atom by up to 60 % (5 % of the
  field's maximum). Slices whose limits lie off the nodes change slightly; the slices of a cell still add up to the same
  integral through it
- `MeasurementsEnsemble.show()` plots along the last ensemble axis that is not exploded instead of raising `IndexError`; exploding every axis raises a `ValueError` that says why. `RealSpaceLineProfiles.show(logscale=True)` works (the keyword reached matplotlib's `Line2D`), with limits computed for positive values with one margin rule, and a warning when there is none. `max_batch_multislice` and the other batch sizes accept NumPy integers. `show_atoms` raises a `ValueError` for a plane that is not a string such as `'xy'`; the pair of viewing angles its documentation offered was never implemented, and the documentation now says so. Also in 1.0.12.
- C-PRISM (`upsample=True`) in single precision chooses the retained modes in double precision. The eigendecompositions
  that pick them are of normal matrices, which square the condition number, so in single precision the weakest
  directions spanned by the built beams (a few 1e-4 of the largest) mixed with the round-off null space and were
  partly dropped: the plane-wave branch, meant to be PRISM exactly, was up to 1e-4 off it on a 50-90 mrad band, by an
  amount set by the GPU's rounding (1e-4 on an RTX 5080, 4e-6 on an RTX 4090). It is now 3e-6 on both. The extra
  double-precision work typically costs about 1 % of the Gram matrix accumulation the compression already does
  (more at large semiangles on coarse grids).
- The band solver (`bloch.solver: band`) solves a single-precision matrix on the host in double precision, as NumPy's
  `eigh` does, and rounds the amplitudes back. Reduced in single precision, the band form was 1.2 to 3.4 times as far
  from the answer as rounding the matrix alone, by an amount that depended on how the BLAS divided its products
  between threads (a 960-beam baddeleyite matrix at 1000 Å: 1.0e-5 to 2.9e-5 of the largest amplitude, 8.5e-6 for
  the rounding). `test_band_solver_in_single_precision_is_as_accurate_as_eigh` failed or passed with the thread
  count. The double-precision solve is as fast or faster on the host (960 to 4000 beams on 8 cores: 1.6 to 2.8 times
  faster, 0.07 against 0.11 s at 960). Only an explicit `solver='band'` with `precision: float32` on the CPU is
  affected; `auto` takes `eigh` there, and the GPU path is unchanged.
- A lazy `DiffractionPatterns.integrate_radial` and `azimuthal_average` of integer counts declare the dtype they
  compute. `integrate_radial` declared the integer dtype of the counts but summed to `int64`, which is now the
  declared and computed dtype (floating point counts keep theirs; with a `sensitivity` the result has the
  configured precision). `azimuthal_average` declared the integer dtype but computed `float64` whatever the
  configured precision, and with `weighting_function="gaussian"` truncated the averages to integers; the averages
  are now in the configured precision, and floating point counts keep their dtype. The step bins of `azimuthal_average`
  summed small integer counts (`uint8`, `int16`, `uint16`) in their own type, which wraps around, so a uniform pattern
  averaged to a different value in every bin; they are summed in the configured precision, which the GPU kernel needs too
  (it only reads floating point values) ([PR #695](https://github.com/abTEM/abTEM/pull/695))
- `ChargeDensityPotential` built in chunks of several configurations (`chunks` greater than 1) gives each chunk the
  charge densities of its own configurations. It paired density *k* with chunk *k* and dropped the rest, so
  per-configuration charge densities were wrong unless every chunk held one configuration, the default ([PR #695](https://github.com/abTEM/abTEM/pull/695))
- Plots: the log scale can be switched on and off for line profiles and complex (domain-coloured) images, which
  raised a `TypeError` because their `set_logscale` took no argument (and, for complex images, then did nothing: it
  now gives the logarithmic amplitude scale and the opacity of `show(logscale=True)` and switches back); the extent of an image converts its y axis with
  the units of the y axis, not the x axis; `PlasmonScatteringEvents.show_cumulative_scattering_events` plots the
  requested integer `num_excitations` instead of the first and no longer prints the axes ([PR #695](https://github.com/abTEM/abTEM/pull/695))
- Measurements: `poisson_noise()` with neither `dose_per_area` nor `total_dose` raises the intended
  `RuntimeError` instead of failing inside NumPy with a NaN dose; `IndexedDiffractionPatterns.normalize_to_spot` keeps
  the reciprocal lattice vectors (it replaced them by the spot positions) and `poisson_noise(dose_per_area=...)` on it
  raises a `RuntimeError` (a missing `@property` made it a `TypeError`); `ScanNoiseTransform` keeps the units and label of
  the images, which it relabelled as counts ([PR #695](https://github.com/abTEM/abTEM/pull/695))
- Bloch waves: `StructureFactor.calculate_scattering_factors` follows the `occupancy`; the excitation-error
  selection of the beams of an orientation uses `<= sg_max`, as the selection without an orientation does, so an
  ensemble no longer writes more beams than it selected when `sg_max` equals a beam's excitation error; an ensemble of
  rotations selects the beams of every member whatever the rounding of the excitation errors of its rotated cells, as
  they differ in the last bits from those of the ensemble (it could have fewer beams than a member, and raised a
  `ValueError` writing them) ([PR #695](https://github.com/abTEM/abTEM/pull/695))
- PRISM: `SMatrix(energy=distribution)` keeps the weights and the ensemble mean of the distribution on its energy axis,
  as `Probe` and `PlaneWave` do, and the measurements of `scan`, `reduce`, `build().scan`, `build().reduce` and
  `transition_potential_scan` are averaged over a distribution flagged `ensemble_mean=True` with those weights, as
  `Probe.scan` averages them (they kept the energy axis, with the weights unused: **Behaviour change:** the result has
  no energy axis, as for `Probe`; with `ensemble_mean=False` it is kept); wave functions keep every energy; the batches
  of the lattice and streamed reductions
  count the real size of an element, so at double precision they hold half the rows instead of exceeding their memory
  budget; the window view of a compressed S-matrix keeps `max_batch_expansion` ([PR #695](https://github.com/abTEM/abTEM/pull/695))
- Potentials and fields: `ChargeDensityPotential` with `repetitions` displaces the repeated atoms of each frozen-phonon
  configuration (every configuration was the undisplaced repeated cell); `depth_profile` works for magnetic fields and
  vector potentials, keeping the components as an ensemble axis (it raised a `RuntimeError`); `GPAWMagneticField` and
  `GPAWVectorPotential` have the labelled component axis of their base classes (it was `None`); the documented default
  `slice_thickness` of `ChargeDensityPotential` and `GPAWPotential` is the 1.0 Å of the code, not 0.5 Å ([PR #695](https://github.com/abTEM/abTEM/pull/695))
- `BlochWaves.rotate` continues the orientation the Bloch waves already have, so `bloch_waves.rotate(a).rotate(b)`
  is `bloch_waves.rotate(a, b)`: the rotations are about fixed axes, in the order given, whether they come in one call
  or several, for angles and for distributions of angles. **Behaviour change:** rotating an already rotated object used
  to discard its rotation and keep only the last. `BlochWaves.orientation_matrix` returns the (3, 3) orientation, and an
  `orientation_matrix` that is not (3, 3) raises a `ValueError` naming its shape ([PR #695](https://github.com/abTEM/abTEM/pull/695))
- Wave function normalization is spelled as for the builders of `Waves` everywhere: `BlochWaves.calculate_exit_waves`
  and `BlochwaveEnsemble.calculate_exit_waves` take the bool `normalize` (default false), as `PlaneWave` does: false
  gives an incident wave of one in every pixel, true normalizes the reciprocal-space intensity of the incident wave to one.
  The `normalization` argument they had, `'values'` or `'amplitude'`, only wrote a label to the metadata (and
  `'amplitude'` made `diffraction_patterns()` raise); it is deprecated: it still works, as a keyword or in its old
  position, without effect on the exit waves, and raises a `FutureWarning`. `Waves.downsample` and `WavesDetector(gpts)`
  keep the normalization of the waves; `Waves.downsample(normalization=...)` is deprecated too, and for one release
  still decides what is preserved (`'values'` the pixel values, `'amplitude'` or `'intensity'` the total amplitude) and raises a
  `FutureWarning`; the default `'values'` it used to have is gone. **Behaviour change:**
  they preserved the pixel values of every wave, so the diffraction patterns of a downsampled `Probe` or normalized plane
  wave summed to (N_new / N_old)² rather than one; they now preserve pixel values only for waves labelled `'values'`
  (as `PlaneWave()` gives) and the reciprocal-space intensity otherwise, as `diffraction_patterns` already takes them.
  `Waves.normalize()` labels its result `'reciprocal_space'`, so that `diffraction_patterns()` of a normalized wave sums to
  one (it divided by the number of pixels once more, to 1 / N²). Waves with no `normalization` label (those of
  `Probe.build()` and of an S-matrix have none) are taken as normalized in reciprocal space, so downsampling waves built
  by hand without a label no longer keeps their pixel values; a stored label that is neither `'values'` nor
  `'reciprocal_space'`, such as the `'amplitude'` that v1.0.11 wrote on Bloch exit waves given `normalization="amplitude"`, makes `downsample` and
  `WavesDetector(gpts)` raise a `RuntimeError` ([PR #695](https://github.com/abTEM/abTEM/pull/695))
- The default scan sampling is the probe's Nyquist sampling, as documented, and is the same for multislice and PRISM.
  `GridScan()` with no `sampling` (and so `Probe.scan`, `SMatrixArray.scan` and `SMatrix.build().scan` without a scan) used
  0.99 of it, a factor from before the number of scan points was counted within rounding of a whole number, while
  `SMatrix.scan` and `SMatrix.transition_potential_scan` used the Nyquist sampling itself: for an extent of a whole number
  of Nyquist pitches the same S-matrix gave 12 × 12 points through one and 13 × 13 through the other. **Behaviour change:**
  the default scan of `Probe.scan` and the other routes has about 1% fewer points per axis (one fewer when the extent
  is within 1% below a whole number of Nyquist pitches, one or two fewer above about 99 points per axis); `LineScan()` with no
  `sampling` shares the change; the pitch is still never coarser than Nyquist, as the number of
  points is rounded up ([PR #695](https://github.com/abTEM/abTEM/pull/695))
- When an installed CuPy, pyFFTW, mkl_fft or PyTorch fails to import, the error raised on using it says that the
  package "could not be imported" and carries the original import error, where it said the package was not
  installed. A CuPy that fails to import warns at `import abtem` when the device is `"gpu"` (once, not twice), a
  plain `ImportError` from mkl_fft no longer makes `import abtem` fail whichever FFT library is configured, and the
  message of a missing FFT library now has the space it lacked. The error of `GPAWPotential` without a usable GPAW
  carries the import error. `AtomsEnsemble` of `.gpw` paths, which raised a bare `AssertionError`, and the
  interactive `show`, which failed with an `AttributeError`, raise the import error of a missing or broken GPAW or
  ipywidgets itself. In `abtem.ebsd` the errors of a missing spglib or h5py carry the import error, and an EBSD
  reference pattern or an EMsoft master pattern made without an importable spglib warns or raises that spglib "could
  not be imported", with the cause, where it said spglib was not installed.
  `abtem.visualize.widgets.ipywidgets_not_installed` and `abtem.inelastic.phonons.Reader`, which abTEM did not use,
  are removed ([PR #697](https://github.com/abTEM/abTEM/pull/697))
- `slider_from_axes_metadata` starts a slider at the coordinate nearest a `default_value` given as a plain Python
  number (it started at the first item), and builds range sliders over axes whose coordinates are Python floats (it
  raised `TypeError`). An index slider given a `default_value` that is not one number starts at the first item for
  every axis length ([PR #697](https://github.com/abTEM/abTEM/pull/697))
- An eager build of a `GPAWPotential` from a `.gpw` path raises the error of reading the file instead of
  `TypeError: Delayed objects are immutable` ([PR #697](https://github.com/abTEM/abTEM/pull/697))
- Errors raised while registering the configuration plugin on dask workers, or inside the scatter-add of an
  infinite projection, reach the caller unchanged instead of being replaced by an unrelated error. The fallbacks
  for `distributed` without `Client.register_plugin` and CuPy without `ufunc.at`, which the dependencies exclude,
  are removed ([PR #697](https://github.com/abTEM/abTEM/pull/697))
- Errors that used to be absorbed reach the caller: a `NotImplementedError` raised inside an override of a scan's
  `_get_weights` (the weights were dropped), an error of the symmetry search of an EBSD reference pattern other than
  spglib finding no symmetry (the pattern was built with the symmetry unknown), and an error of the strain check of a
  default box other than a box with no whole repetition or a cell without a third vector (the check was skipped)
  ([PR #697](https://github.com/abTEM/abTEM/pull/697))
- abTEM warns once, where the configuration is loaded, about a section of keys that a configuration file or an
  environment variable sets to a value (for example `diagnostics: true` or `ABTEM_DIAGNOSTICS=1`); every key in it
  reads its default, as before, but did so silently ([PR #697](https://github.com/abTEM/abTEM/pull/697))
- A NumPy array works as an operand of a device array on the Metal (MPS) device, on either side of the arithmetic,
  comparison and bitwise operators (not `//`, which device arrays do not support). The host array is moved onto the
  device first, so the device side wins: a float64 host operand is narrowed to the device's float32, and a dtype Metal
  lacks (`uint8`, `int16`, `float16`) raises a `RuntimeError`, also with the `cpu` torch device.
  `device_array == host_array` raised "Expected all tensors to be on the same device", and with a host array, `!=`,
  `<`, `<=`, `>`, `>=`, `%`, `&`, `|` and `^` raised a `TypeError`. The in-place operators (`+=`, `-=`, `*=`, `/=`)
  take a host array now and update the array in place and in float32; with the `cpu` torch device they rebound the
  tensor, and could turn it float64. The tensor methods a device array forwards (`take`, `clip`, ...) take one too.
  This surfaced as `Images == Images` between a host and a device object failing in one operand order
  ([PR #691](https://github.com/abTEM/abTEM/pull/691))
- `BlochWaves` no longer fails on macOS for complex structure matrices of an even number of about 2900 beams or
  more (a quartz rotation series at `g_max=3` and `sg_max=0.5` with 3233 beams, for example). Apple's Accelerate
  returns the real workspace size of `ZHEEVD`, 1 + 5n + 2n², in single precision, which rounds an odd size above
  2²⁴ down below the minimum, so LAPACK refused the call with "Illegal value in argument 10 of internal zheevd"
  (SciPy) or "Eigenvalues did not converge" (NumPy). The complex Hermitian solver on macOS is now `ZHEEVR`, which
  needs a far smaller workspace and was also faster on an Apple M2: 0.60 against 0.87 s at 1300 beams, 12.5 against
  22.7 s at 3233, and a rotation series of 11 frames at 1299 beams 7.7 instead of 10.4 s. The diffraction patterns
  are unchanged to rounding. Real matrices and other platforms are not affected. The eigenvectors of a complex
  matrix are written to an array of their own, not over the matrix when it may be overwritten
- `AnnularDetector.show()` can be drawn: its one region made a one-colour colormap that matplotlib refused when
  rendering the figure ("data mapping points must start with x=0 and end with x=1"). The detectors with several
  regions keep their colours ([PR #677](https://github.com/abTEM/abTEM/pull/677))
- PRISM with a downsampled S-matrix (`downsample="cutoff"`, the default, or an angle) keeps the full grid's
  antialias cutoff. **Behaviour change:** at `interpolation=1`, `PixelatedDetector` with `max_angle="cutoff"` or
  `"valid"` (the default) returns the pattern size that multislice returns, and the dummy probes of the
  `SMatrix` report the full grid's cutoff angles. Before, the patterns were cropped to about two thirds of that
  cutoff, and to a different size along x and y on a grid sampled differently along them. For the cubic Si cell
  (5.43 Å) on a 56 x 64 grid at 100 keV, patterns of (26, 22) pixels become (38, 38), and the cutoff angles of
  the dummy probes, 88.6 mrad unbuilt and 88.6 x 75.0 mrad for the built S-matrix, become 129.5 mrad. At a
  larger interpolation factor the patterns lie on the coarser grid of the reduction and extend to the same
  cutoff angle. At `interpolation=1` the same applies to core-loss PRISM
  (`SMatrix.transition_potential_scan`): its pixelated and flexible annular outputs have the sizes of core-loss
  multislice. The automatic outer angle of `AnnularDetector` and `FlexibleAnnularDetector` follows the full
  grid's cutoff at every interpolation, for a window that spans the downsampled grid. Results with
  `max_angle="full"` or a numeric angle, and with `downsample=False`, are unchanged
- A numeric `downsample` below the full grid's antialias cutoff caps the cutoff of the downsampled S-matrix at
  the edge of the downsampled grid. **Behaviour change:** for the cubic Si cell (5.43 Å) on a 56 x 64 grid at
  100 keV with `downsample=60`, a 20 x 20 grid with an edge at 68.2 mrad, and `interpolation=1` (or
  `upsample=True`), `PixelatedDetector("cutoff")` gives (20, 20) pixels instead of (14, 12), and `"valid"` (14, 14)
  instead of (10, 8). The cutoff angles of the dummy probes are 68.2 mrad instead of 47.7 mrad, and
  `AnnularDetector(inner=30)`, with its automatic outer angle, collects out to 68.2 mrad instead of 47.7 mrad. Its
  signal rises by a factor of 2.03 at the centre of the one-cell-thick cell and 2.01 at (1.0, 1.5) Å, and by 1.76
  and 1.74 for a cell two cells thick
- `SMatrix`, `Waves.downsample` and `WavesDetector(gpts)` record the band limit of their downsampled waves in the
  metadata key `antialias_sampling`, the sampling of the grid whose antialias aperture band-limited the waves,
  instead of the pixel count `adjusted_antialias_cutoff_gpts`, which holds only at the extent it was counted on.
  `Waves.downsample` and `WavesDetector(gpts)` also record the sampling of the coarsest grid the waves were
  resampled onto in `coarsest_sampling`, where their content ends. Waves stored with the old key read as before.
  **Behaviour change:** the cutoff angles of waves resampled by `Waves.downsample` or `WavesDetector(gpts)`
  survive `Waves.tile`; the waves of `Probe(energy=100e3, semiangle_cutoff=20, gpts=(56, 64), extent=(10, 12))`
  downsampled to `"cutoff"` and tiled by (2, 2) report 66.6 x 64.8 mrad, where they reported 33.3 x 32.4 mrad.
  The cutoff angles, the `"cutoff"` and `"valid"` patterns and the bins of a `FlexibleAnnularDetector` of such
  waves that are neither tiled nor given another extent are those of before, however often they are resampled;
  the changes to `SMatrix` are the ones in the neighbouring entries
- The batches of the compressed reduction of a C-PRISM window smaller than the downsampled grid are sized for the
  grid the detectors read. A `PixelatedDetector` detects on the downsampled grid, but the positions per batch
  followed the window, so a batch of patterns held as many times the budget as the downsampled grid has pixels per
  window pixel: 2.08 times for a (24, 32) window in a (40, 40) grid (1600 / 768 pixels) and 64 times for a
  128 x 128 window in a 1024 x 1024 grid. The budget is `dask.chunk-size` (`dask.chunk-size-gpu` on a GPU) for the batches of an
  arbitrary list of positions, and 1 GiB for the lattice reduction of a `GridScan`. Every other detector reads the window, and the
  values do not change
- C-PRISM (`upsample=True`) with a window smaller than the downsampled grid, an explicit `window_gpts` or the
  automatic window of a large cell, detects the diffraction patterns of a `PixelatedDetector` on the downsampled
  grid, at the angular sampling of the cell, as multislice does, on the same grid whichever other detectors share
  the scan. Before, a lazy scan declared a different shape and angular sampling than it computed, a frozen-phonon
  scan or a multi-energy scan with a numeric `max_angle` raised `ValueError`, and a pattern scanned together with
  a `FlexibleAnnularDetector` or `WavesDetector` lay on the window's coarser grid. **Behaviour change:** for the
  cubic Si cell (5.43 Å) on a 56 x 64 grid at 100 keV with `interpolation=2`, `window_gpts=(24, 32)` and
  `downsample="cutoff"`, `PixelatedDetector("cutoff")` gives (38, 38) pixels at 6.82 mrad instead of (16, 18),
  `"valid"` (26, 26) instead of (12, 12), and `resample="uniform"` (38, 38) at 6.82 mrad instead of (16, 14) at
  11.4 mrad. The automatic `FlexibleAnnularDetector` has 124 bins instead of 76, and the cutoff angles of
  `SMatrix.dummy_probes()` are 125.0 x 127.8 mrad instead of 90.9 x 93.7 mrad. The automatic outer angle of
  `AnnularDetector` and `FlexibleAnnularDetector` follows these cutoffs (`AnnularDetector(inner=50)` collects out
  to 125.0 mrad instead of 90.9 mrad). Core-loss PRISM with `interpolation=2` on an 8 x 6 Å cell has the sizes of
  the full window, (16, 12) and (12, 8) pixels and 74 bins instead of (10, 8), (8, 6) and 46 bins. Plain PRISM and
  C-PRISM with a window that spans the downsampled grid already detected their patterns on that grid
- C-PRISM (`upsample=True`) with a window smaller than the downsampled grid gives a `PixelatedDetector` the same
  diffraction patterns below the blend angle whichever other detectors share the scan. Before, next to a
  `WavesDetector` or a real-space `PixelatedDetector` the patterns were taken from the window propagated from the
  reference depth to the exit surface on the window's own periodic grid, and differed by 2.3 % of their maximum
  (cubic Si cell on a 56 x 64 grid at 100 keV, `interpolation=2`, `window_gpts=(24, 32)`, `downsample=False`).
  Next to an `AnnularDetector` or `SegmentedDetector` the patterns were stitched to the plane-wave reduction at
  that detector's band edge instead of at the blend angle. That moved them by 2.6e-4 of the maximum next to
  `AnnularDetector(inner=50)` at the default blend and 2.6e-3 with `blend_angle=80`, by 0.81 (`GridScan`) to 0.91
  (`CustomScan`) of the maximum next to a bright-field `AnnularDetector(inner=0, outer=15)`, and by 2.4 times the
  maximum next to `SegmentedDetector(2, 4, 10, 50)` with `blend_angle="aperture"`. Any other detector next to one
  that reads the wave (a `WavesDetector` or a real-space `PixelatedDetector`) changes at rounding level, about
  1e-15 of its maximum in float64 and a few 1e-7 in float32 (at most 1.3e-15 and 4.4e-7 measured), in a cropped
  window and, with `method="modes"` (the default on a GPU) or a `max_batch_expansion` number, on the full window
- C-PRISM (`upsample=True`) gives every detector the value it has when scanned alone, whichever other detectors
  share the scan ([#664](https://github.com/abTEM/abTEM/issues/664)). The blended reduction routed the detectors
  of a list all or nothing: one detector it could not route (a `WavesDetector`, a `FlexibleAnnularDetector`, a
  real-space `PixelatedDetector`) sent every detector to the unrouted reduction, which at the default blend is the
  plain interpolated one. And the blend angle was snapped to the largest band edge of any detector of the list
  below it, so one detector's band moved the cut of every other. Now each detector is routed on its own, and only
  a band that straddles the blend angle is snapped, to its own inner edge. Detectors that read the same reduction
  share it: the bands below the cut and the unroutable detectors at the default blend, and all the bands above the
  cut. On cubic Si (1, 1, 8) on a 56 x 64 grid at 100 keV with `interpolation=2` (automatic blend angle
  62.5 mrad), `AnnularDetector(inner=70)` next to a `WavesDetector` or a `FlexibleAnnularDetector` moved by 0.18
  of its maximum, on the full window and with `window_gpts=(24, 32)`; with that window and `blend_angle=80`,
  `AnnularDetector(50, 100)` next to `AnnularDetector(60, 70)` moved by 0.24, and a
  `PixelatedDetector(max_angle="cutoff")` next to a `WavesDetector` by 2.8e-3 above the blend angle (0.29 with
  `blend_angle="aperture"`). On Si (1, 1, 2), `reduce(method="modes")` of `AnnularDetector(inner=50)` next to a
  `WavesDetector` moved by 2.5e-2. Every single-detector scan without a `blend_taper` is unchanged. With a
  `blend_taper`, a band that lies wholly below the blend angle was snapped to its own outer edge when scanned
  alone, which put it inside the taper; it now keeps the blend angle, so the taper ends at the blend angle as
  documented. On the same Si (1, 1, 8) cell with `blend_angle=80` and `blend_taper=10`, `AnnularDetector(60, 70)`
  scanned alone changes by 0.55 (full window) to 0.58 (`window_gpts=(24, 32)`) of its maximum, and
  `AnnularDetector(0, 30)` by 2.8e-2 to 4.5e-2. A list of detectors that read different branches now takes one
  reduction per branch instead of one for the whole list
- The wave functions (`WavesDetector`) and real-space intensities (`PixelatedDetector(reciprocal_space=False)`)
  of a C-PRISM window smaller than the downsampled grid, including the automatic window (for example 112 x 112
  of the 128 x 128 downsampled grid for Si (4, 4, 8) on 192 x 192 at 200 keV with `interpolation=4`), are
  propagated from the reference depth to the exit surface on the zero-padded full grid and cropped back to the
  window ([#665](https://github.com/abTEM/abTEM/issues/665)). Before, the propagation ran on the window's own
  grid, which is periodic with the window, so the probe tails it moved past one edge of the window re-entered at
  the opposite edge. Both branches of a blend with an explicit `blend_angle` are propagated this way. On windows
  smaller than the probe, the largest error of the real-space intensity against the waves of the full window
  cropped to the same pixels, as a fraction of its maximum, falls from 1.1e-1 to 3.4e-2 for Si (1, 1, 8) (43 Å) on
  a 56 x 64 grid at 100 keV, `interpolation=2`, `window_gpts=(32, 40)`, from 2.3e-2 to 1.1e-2 with
  `window_gpts=(40, 48)`, and from 3.3e-1 to 9.1e-2 for Si (1, 1, 16) (87 Å) with `window_gpts=(32, 40)`. On
  windows that cover the probe the change is small. The tails that leave the window are now lost, as the tails
  beyond the window already were when the matrix was cropped, so a diffraction pattern computed from the
  returned wave of a window smaller than the probe carries less of the bright-field disk than before. For
  diffraction patterns use a `PixelatedDetector`, which is detected from the window at the reference depth and is
  not affected. The waves of a window that spans the downsampled grid are bitwise unchanged
- C-PRISM ignores `max_batch_expansion` whenever the reduced wave functions are cropped, as the docstrings
  said. `SMatrix(upsample=True, max_batch_expansion=...)` raised a `ValueError` on every scan when the automatic
  window came out smaller than the downsampled grid (for example 80 x 80 of 88 x 88 for Si (4, 4, 2) on
  128 x 128 at 200 keV with `interpolation=2`), and so did `reduce(max_batch_expansion=...)` on a cropped window
  with a `blend_angle`. Passing it together with a cropping `window_gpts` to `SMatrix` still raises
- PRISM averages a `CTF` ensemble with `ensemble_mean=True` once, over the result. The eager `SMatrix.reduce` and
  `SMatrix.scan` with a potential ensemble, exit planes and such a CTF returned the values of the wrong exit
  plane, or raised a broadcast `ValueError` when the number of defoci differed from the number of exit planes,
  and `reduce(lazy=True, disable_s_matrix_chunks=True)`, the lazy default on a GPU and with `upsample=True`,
  averaged over a scan axis instead. `CompressedSMatrixArray.reduce` averages the ensemble with every `method`
  and with `blend_angle`; it did so only with `method="expand"` and no `blend_angle`, the CPU default
- The PRISM reductions `SMatrix.reduce` and `SMatrix.scan` leave the `CTF` they are given as it is. Before, a single-energy
  reduction set its grid and energy in place, so `ctf.gpts`, `ctf.extent` and `ctf.energy` held the S-matrix's
  afterwards, and the tasks of a lazy graph shared the one CTF. A lazy CPU scan of a frozen-phonon ensemble with a cropped C-PRISM
  window and a `PixelatedDetector` reaching past the blend cut, whose two branches match the CTF to the window and
  to the plane-wave period, could therefore sample the soft aperture of one configuration on the other grid
  (15.91 x 13.63 mrad per pixel for a (24, 32) window of a (56, 64) grid, 13.63 x 13.63 mrad for its period). That
  configuration's pattern was wrong by about 1 % at the edge of the aperture, 3e-3 of the maximum after the mean
  over three configurations, intermittently in repeated runs of the test of this case
- Double-channel core-loss multislice (`double_channel=True`, the default) could use the transmission function of
  another slice, so repeated runs differed, with or without frozen phonons
  ([#578](https://github.com/abTEM/abTEM/pull/578)). Double-channel core-loss results computed with 1.0.10 or
  1.0.11 should be recomputed.
- Lazy waves and diffraction patterns whose dask array is split along the grid (several chunks along `x` or `y`, as
  `chunks="auto"`, a Zarr file or `rechunk` can give) are rechunked to one chunk along the grid before any operation
  that needs the whole grid. Each block was transformed on its own: `apply_ctf` and the other transfer functions,
  `PixelatedDetector` without `max_angle`, `ensure_reciprocal_space`, `ensure_real_space`, `convolve`,
  `FresnelPropagator.propagate`, `abtem.core.fft.fft2`/`ifft2`/`fftn` on dask arrays, `Waves.downsample` and
  `DiffractionPatterns.crop` gave wrong values or a wrong shape without a warning, and `diffraction_patterns`,
  `multislice`, the annular detectors, `PixelatedDetector` with a `max_angle` and `DiffractionPatterns.bandlimit`,
  `block_direct`, `interpolate` and `index_diffraction_spots` raised. The ensemble
  chunks of such an array are chosen again by dask, so that a block holds the whole grid of as many members as fit
  dask's `array.chunk-size`. Arrays whose grid is in one chunk are unchanged
  ([PR #651](https://github.com/abTEM/abTEM/pull/651))
- `to_hyperspy` listed the axes of the signal in an order other than the data's: with `transpose=False` the `x` and
  `y` axes carried each other's size and calibration, and with two or more ensemble axes (such as the scan axes of a
  4D-STEM export) the ensemble axes did, for either value of `transpose`. The axes now follow the order of the
  exported array; the exported data are unchanged ([PR #651](https://github.com/abTEM/abTEM/pull/651))
- `PolarMeasurements.to_diffraction_patterns` returned float32 whatever the precision of the polar data, and
  `DiffractionPatterns.interpolate` computed its interpolation weights in float32, which limited float64
  interpolations to between $10^{-6}$ and $10^{-4}$ relative, growing with the pattern size. Both now keep the
  precision of the data, and integer polar counts get the configured precision ([PR #651](https://github.com/abTEM/abTEM/pull/651))
- **Behaviour change:** `DiffractionPatterns.polar_binning` (and `radial_binning`) raises a `TypeError` for complex
  diffraction patterns, for example from `Waves.diffraction_patterns(return_complex=True)`, instead of returning
  complex polar measurements whose conversion to diffraction patterns kept only the real part. Bin the
  `.intensity()` instead ([PR #651](https://github.com/abTEM/abTEM/pull/651))
- PRISM handles a potential with several ensemble axes, such as an `EnergyResolvedAtomsEnsemble` (energy loss
  x configuration): `SMatrix.build`, `reduce`, `scan` and `transition_potential_scan`, eager and lazy, match
  multislice. The lazy build failed with "Chunks and shape must be of the same length/dimension", which also
  stopped the elastic `reduce` and `scan` without `upsample`, eager and lazy. With `ensemble_mean=True`, the eager
  `upsample=True` reduction and the eager `transition_potential_scan` raised an `IndexError`. Results with at
  most one potential ensemble axis are unchanged ([PR #650](https://github.com/abTEM/abTEM/pull/650))
- `RealSpaceMultislice` applies the tilt of the wave function, as `FourierMultislice` does at orders 1 and 2: the
  beams are translated by `tan(tilt)` per unit depth. It ignored the tilt (of `Waves`, `Probe`, `PlaneWave` and tilt
  ensembles) without any message, in both expansion scopes and in the core-loss multislice
  ([Issue #627](https://github.com/abTEM/abTEM/issues/627), [PR #628](https://github.com/abTEM/abTEM/pull/628))
- `FresnelPropagator(order="exact")`, the default of `FourierMultislice`, propagates tilted beams exactly: it applied
  tilt as the first-order translation `tan(theta) * dz`, so the wave was propagated paraxially about the beam
  direction (a phase error of 0.015 rad per 1 Å slice at 100 mrad and 200 eV, 0.09 rad at 300 mrad). Results for
  tilted beams change, growing with the tilt; untilted beams and `order=1` and `2` are unchanged
  ([PR #626](https://github.com/abTEM/abTEM/pull/626))
- `block_direct=True` in `Waves.diffraction_patterns` blocked a fixed 1 mrad radius. It now blocks the
  bright-field disk plus a margin for a probe with a semiangle cutoff, as `DiffractionPatterns.block_direct()`
  does. For a plane wave, or a cutoff below half a pixel, it blocks the zero-frequency pixel only, now also
  with `fftshift=False` ([PR #484](https://github.com/abTEM/abTEM/pull/484))
- Lazy diffraction patterns of complex128 waves were declared float32, so later dask reductions
  accumulated in float32; they now keep the precision of the waves
  ([PR #484](https://github.com/abTEM/abTEM/pull/484))
- `GPAWPotential` for the new-style GPAW calculator API (GPAW 26+), and `GPAWPotential.from_file` on
  old-style restarted calculators ([PR #325](https://github.com/abTEM/abTEM/pull/325))
- `GPAWPotential` single-calculator `frozen_phonons` ensemble building
  ([PR #327](https://github.com/abTEM/abTEM/pull/327)), plus removal of dead and broken code from
  `GPAWPotential` and `GPAWParametrization` ([PR #328](https://github.com/abTEM/abTEM/pull/328))
- `FieldArray.tile()` for vector-valued fields, and unsupported `frozen_phonons`/`repetitions` on magnetic
  fields now raise instead of being silently ignored ([PR #326](https://github.com/abTEM/abTEM/pull/326))
- Silent corruption in eager multislice for potentials with two or more ensemble axes
  ([PR #333](https://github.com/abTEM/abTEM/pull/333))
- `numba` `TypingError` in quasi-dipole interpolation on some numba/numpy pairings
  ([PR #332](https://github.com/abTEM/abTEM/pull/332))
- Single-point `GridScan` failing when built lazily ([PR #342](https://github.com/abTEM/abTEM/pull/342))
- `LinearAxis` losing its offset under dask ensemble chunk partitioning
  ([PR #344](https://github.com/abTEM/abTEM/pull/344))
- Nondeterministic atom loss in `orthogonalize_cell`, and a hardened Gram-Schmidt fallback
  ([PR #345](https://github.com/abTEM/abTEM/pull/345))
- Repeated axis labels and colorbar overlap in exploded spectrum panels, and silently returned zeros for
  single-configuration TDS ([PR #351](https://github.com/abTEM/abTEM/pull/351))
- Azimuthal convention in `prism_coefficients`, which reflected azimuthally dependent aberrations in a PRISM
  reduction with a `CTF`, and exit planes not being remapped when slicing a `PotentialArray`
  ([PR #318](https://github.com/abTEM/abTEM/pull/318))
- `numpy` 2.5 test failures caused by an ASE deprecation warning
  ([PR #343](https://github.com/abTEM/abTEM/pull/343))
- `Probe.transition_potential_scan` raised for a scan split into more than one chunk (for example through
  `max_batch`) unless the scattering sites were passed explicitly
  ([PR #353](https://github.com/abTEM/abTEM/pull/353))
- Colorbars did not span multi-row exploded plots, and neighbouring panels could abut closely enough for
  their tick labels to collide ([PR #354](https://github.com/abTEM/abTEM/pull/354))
- Multi-GPU hardening, and the configuration fix found while chasing it
  ([PR #346](https://github.com/abTEM/abTEM/pull/346))
    - **The client's configuration now reaches `distributed` workers.** *ab*TEM resolves configuration
      inside each task, and worker processes start fresh and previously saw only the YAML defaults, so
      any distributed computation with a non-default configuration silently used the defaults instead —
      most consequentially `precision`, which meant `float64` runs were computed in `float32`.
      Distributed results obtained with a non-default configuration are worth repeating. Applies to any
      distributed client, CPU clusters included
    - `to_zarr()` on a lazy result honours `dask.multi-gpu`; it previously ignored the flag and ran the
      whole computation on a single device
    - `cupy.fft-cache-size` defaults to `auto` — 25 % of each device's memory, resolved per device —
      rather than unlimited. `-1` restores unlimited, `0 MB` disables the cache, and a size such as
      `512 MB` sets a fixed bound. A single plan larger than the bound runs uncached with a warning
      instead of raising
    - New config keys `dask.multi-gpu-rmm-pool` and `dask.multi-gpu-devices`, for an RMM memory pool per
      worker and for restricting the cluster to a subset of GPUs
    - Automatically sized scan batches are halved on grid sizes that force cuFFT's Bluestein fallback,
      which needs a much larger FFT workspace
    - Warnings replace silent fallbacks: multi-GPU requested but declined (with the reason), a missing
      `if __name__ == "__main__"` guard, and a grid size that forces the Bluestein fallback (naming the
      next fast size)
- Distribution weights (`gaussian`, `lorentzian`, `voigtian`, `pseudo_voigtian`, `from_values`) are now
  applied as probabilities when an ensemble is reduced
  ([PR #466](https://github.com/abTEM/abTEM/pull/466), [issue #305](https://github.com/abTEM/abTEM/issues/305)).
  They previously multiplied the wave amplitude, which gave wrong partial-coherence results:
    - **STEM probes ignored the weights.** Each ensemble member was normalized after weighting, so
      `Probe(defocus=gaussian(σ))` averaged its samples equally, as if the distribution were a top-hat.
      For a 200 kV, α = 25 mrad probe, the peak of the reduced intensity is 1.76× the old value at
      σ = 2.5 nm (25 Å) and 2.21× at σ = 5 nm (50 Å). STEM results with a defocus distribution are
      worth repeating
    - **HRTEM spreads were too narrow.** Weights on the amplitude entered the intensity squared, so a
      Gaussian of standard deviation σ acted as one of σ/√2, and Lorentzian and Voigt spreads gained
      $x^{-4}$ tails
    - The weights of tilt, energy and aperture distributions were ignored
    - Each ensemble member is now the unweighted wave function for its parameter value, the ensemble axis
      carries the weights, and `reduce_ensemble()` returns $\sum_i p_i I_i / \sum_i p_i$. Frozen-phonon
      results are unchanged. `reduce_ensemble(axis=...)` reduces an axis kept with `ensemble_mean=False`,
      and `.sum()`/`.mean()` over a weighted axis warn that they ignore the weights
    - The `.weights` of the distributions now sum to one (previously their squares did), and
      `normalize="intensity"`/`"amplitude"` are deprecated. A `gaussian(σ)` defocus spread corresponds to
      the 1/e focal-spread width `focal_spread = √2·σ` of the temporal envelope
- The Bloch-wave metric $M = \mathrm{diag}\big((1 + g_z/K)^{-1/2}\big)$ was applied inconsistently
  ([PR #448](https://github.com/abTEM/abTEM/pull/448)):
    - The eigendecomposition path (`calculate_diffraction_patterns`) and the matrix-exponential path
      (`calculate_scattering_matrix`) disagreed off zone axis, by up to $1.4 \times 10^{-4}$ in amplitude
      for Si 7° off [001] at 100 keV; they now agree to $10^{-13}$
    - The wave-equation forms (`use_wave_eq=True` and `"exact"`) carried the metric of the standard form,
      where it does not belong. Without it, `"exact"` agrees with the full Helmholtz equation to
      R = 0.03–1 % (previously up to 33 %), and better with multislice off zone axis: R against exact
      multislice drops from 6.7 % to 3.5 % for Si at 100 keV, 1000 Å, 7° off zone axis
    - `use_wave_eq=False` now solves the textbook Bloch-wave equation exactly, which moves its results by
      up to about 5 % R at 100 keV off zone axis. They move *away* from the full Helmholtz equation: the
      old, inconsistent metric approximated the $\gamma^2$ term that the textbook equation drops. The
      default `"exact"` form is the accurate choice
- Multi-energy `BlochWaves` methods that answered silently for the first energy only, and multi-energy
  `calculate_exit_waves(lazy=False)` / `calculate_diffraction_patterns(lazy=False)`, which returned a lazy
  result or raised ([PR #456](https://github.com/abTEM/abTEM/pull/456))
- `StructureFactor.get_projected_potential` ignored `sampling`, failed on an integer `gpts` and on a
  sequence `slice_thickness` ([PR #456](https://github.com/abTEM/abTEM/pull/456)), and `StructureFactorArray.get_projected_potential` ignored its
  `lazy` argument ([PR #487](https://github.com/abTEM/abTEM/pull/487))
- `IndexedDiffractionPatterns.sort()` always raised, and `positions_dict` returned three entries
  whatever the number of spots ([PR #456](https://github.com/abTEM/abTEM/pull/456))
- `index_diffraction_spots` on an energy ensemble indexed every member with the highest energy; each
  member now uses its own wavelength ([PR #446](https://github.com/abTEM/abTEM/pull/446))
- `BlochwaveEnsemble` rotations failed with SciPy 1.18, and eager (`lazy=False`) ensemble results gave
  every orientation the last orientation's pattern ([PR #450](https://github.com/abTEM/abTEM/pull/450))
- A-, B- and C-centred cells crashed `StructureFactor`, and their detection used the wrong centring
  vectors, which would have removed allowed reflections such as graphene's (100) ([PR #487](https://github.com/abTEM/abTEM/pull/487))
- A `CrystalPotential` without `seeds` is one crystal per simulation: every lazy scan block, potential chunk
  and backscattering pass sees the same mosaic of frozen-phonon configurations. The mosaic, and with
  `num_frozen_phonons` the member seeds, follow from the seeds of the unit's `FrozenPhonons`, so a seeded unit
  makes the crystal reproducible; two crystals made from one `FrozenPhonons` unit are the same crystal, and
  independent crystals need different `seeds`. `seeds` also accepts an int or a list, as documented
  ([PR #524](https://github.com/abTEM/abTEM/pull/524))
- `TransmissionFunction` could not be run through multislice, sliced or loaded with `from_zarr`, and
  `PotentialArray.transmission_function` dropped the potential's exit planes, ensemble axes and metadata
  ([PR #524](https://github.com/abTEM/abTEM/pull/524))
- Lazy results declare the dtype their blocks return, which is also the eager result's dtype. `Waves.dtype`
  is the dtype of the array instead of the configured precision, and lazy FFTs, transforms, detectors and
  measurements of 64-bit data under `float32` (or 32-bit data under `float64`) no longer declare, and
  accumulate reductions in, the configured precision. `Waves.multislice` and
  `Waves.transition_potential_multislice` cast waves in the other precision to the configured one before
  propagating, so every path returns the configured precision ([PR #524](https://github.com/abTEM/abTEM/pull/524))
- Backscattered and full-expansion real-space multislice, detector output declarations, and smaller fixes
  ([PR #499](https://github.com/abTEM/abTEM/pull/499))
    - Backscattered waves of an ensemble potential (frozen phonons, `CrystalPotential`) are now back-propagated
      per configuration, through that configuration's own slices; before, any ensemble potential raised
      `Wrong shapes`, or returned wrong backscattered waves when the number of configurations equalled the
      number of exit planes. Backscattering now requires `potential.exit_planes` to start with the entrance
      plane `-1`, and raises a `ValueError` otherwise (exit planes such as `(2, 5)` returned all zeros). The
      back-propagation holds one summed slice per exit plane instead of every slice of the configuration
    - The full-expansion multislice lost its correction term at every `potential_chunk_size` boundary, so
      transmitted and backscattered waves depended on the chunk size (backscattered waves by about 100 % of
      their maximum in the test case). It now gives the one-chunk result for every chunk size
    - The full-expansion series raised `NotConvergedError` for a wave that is exactly zero (identical
      consecutive slices, a slab followed by vacuum, an empty potential)
    - `PixelatedDetector(reciprocal_space=False)` and `WavesDetector(gpts=...)` now declare the shape and
      sampling of what they return, so scans, multislice, PRISM and lazy `detect` work with them;
      `PixelatedDetector(reciprocal_space=False, resample="uniform")` raises a `ValueError`
    - `SegmentedDetector(outer=None)` no longer crashes eagerly or integrates to a stale angle, and no radial
      detector writes the automatic outer angle onto the detector it is given
    - `build(first_slice, last_slice)` of a potential declares its own slice count and exit planes
    - `DiffractionPatterns.block_direct()` no longer grows an array-valued `semiangle_cutoff` in place, and
      GPAW's radial atom solvers no longer swap the process-wide `sys.stdout`
    - **Behaviour change:** an `AnnularDetector` with an automatic outer angle (`outer=None`) now integrates to
      `min(waves.cutoff_angles)` instead of its floor, the angle `show` draws and PRISM already used. Detected
      values change by up to 1.2e-3 relative (WSe2, 100 keV, `inner=50`), so results computed earlier shift
      slightly
- Changed results of `integrate_gradient` and `block_direct()`, and fixes to lazy `Waves.normalize()`, eager
  `SMatrix.build()`, `GPAWPotential` with a trajectory and arithmetic between CPU and GPU data
  ([PR #556](https://github.com/abTEM/abTEM/pull/556))
    - **Behaviour change:** `Images.integrate_gradient` shifts every image of an ensemble so that its own
      minimum is 0. An eager ensemble previously shared one constant, the minimum over the whole ensemble, and
      a lazy result was shifted by the minimum of each dask block, so it depended on the chunking. Only the
      offset of an ensemble member differs; a single image gives the same result. This applies to
      `DiffractionPatterns.integrated_center_of_mass` as well
    - **Behaviour change:** `DiffractionPatterns.block_direct()` without a `semiangle_cutoff` in the metadata
      blocks only the zero-angle pixel: the default radius is half the smaller angular sampling. It was the
      larger angular sampling, which also zeroed the neighbouring pixels (four, for similar samplings); for the
      pattern of a single unit cell those are the first-order reflections. Patterns with a `semiangle_cutoff`
      and calls with an explicit `radius` are unchanged. With `margin=True` and no `radius`, the margin (the
      larger angular sampling) is added to the new, smaller radius, so fewer pixels are blocked than before
    - Lazy `Waves.normalize()` raised `AttributeError`; it now gives the eager result for any chunking,
      whether the waves are stored in real or reciprocal space
    - Under `float64` the eager `SMatrix.build()` stored `complex64` plane waves; it now follows the configured
      precision, as the lazy build does. The eager S-matrix, on the device or on the host, is `complex128` and
      takes twice the memory it did; `float32` is unchanged
    - Eager `SMatrix.build()` with `store_on_host=True` raised `AttributeError` on the CPU device
    - A `GPAWPotential` of a single calculator with an `AtomsEnsemble` or `EnergyResolvedAtomsEnsemble` as
      `frozen_phonons` raises a `ValueError` at construction. It was accepted, and then raised `TypeError` in
      every build and multislice. One calculator takes `FrozenPhonons`; for a trajectory, pass one calculator
      per frame
    - Arithmetic between CPU and GPU data (an array object with CuPy data and a dask array of NumPy chunks or
      an array object with CPU data, or the reverse) gives the GPU result: the side on the host is moved to the
      device, in either operand order, and a lazy one block by block at compute time. It raised CuPy's
      `TypeError`, for two lazy operands only at compute time. NumPy scalars and Python numbers are handled as
      before
- Slice, grid and scan counts one too many when the step divides the extent exactly, precision-dependent and
  overlapping `DiffractionPatterns.azimuthal_average()` bins, and the license file missing from the wheel
  ([PR #564](https://github.com/abTEM/abTEM/pull/564))
    - **Behaviour change:** a `slice_thickness` or `sampling` that divides the depth or extent exactly gives
      exactly that many slices or grid points. Rounding noise in the quotient (`10.8 / 0.3` is
      `36.00000000000001`) used to add one: 37 slices of 0.2919 Å instead of 36 of 0.3 Å, `gpts=(37, 19)`
      instead of `(36, 18)`. This applies to `Potential`, `CrystalPotential`, `Grid`, `GridScan`,
      `Images.interpolate`, the line-profile `interpolate`, the detectors' `resample`, the grid of
      the default grid of `Potential` and the target grid of `commensurate_gpts`. A quotient with a genuine
      remainder still rounds up. A repeated `GPAWPotential` with a transformed cell now matches the tiled
      one-cell potential, where its slices took one z sample more from the sixth slice on
    - **Behaviour change:** `LineScan(sampling=...)` with `endpoint=True` (the default) spaces its positions
      at or below the requested sampling, like `GridScan(endpoint=True)`: 10 Å at 0.3 Å gives 35 positions,
      not 34 positions 0.303 Å apart
    - A zero-length `LineScan` with a sampling, and an axis of zero extent in a `GridScan` with
      `endpoint=False`, have one position and simulate it, where a scan raised an error.
      `Images.interpolate_line` over a zero-length line gives the value at that point for `width=0` and
      raises `ValueError` for `width > 0`
    - **Behaviour change:** the step bins of `DiffractionPatterns.azimuthal_average()` are the half-open rings
      `c - width / 2 <= r < c + width / 2`. The default bins no longer overlap: every pixel counts in exactly
      one bin, and bin 0 is the direct beam alone. Each bin averages about half as many pixels as before.
      `width` is the full width of the ring, so `width=1.5` gives a ring of full width 1.5, where it gave 3.
      Which pixels a bin holds no longer depends on the precision or the pattern size, and a lazy result has
      the shape of the eager one. The Gaussian weighting is unchanged. A lazy call with an unknown
      `weighting_function` raises at the call, not at `compute()`
    - The wheel ships the `LICENSE` file
- PRISM with several exit planes, ensembles and single positions
  ([PR #563](https://github.com/abTEM/abTEM/pull/563)):
    - **Behaviour change:** PRISM `reduce` without a scan, and `reduce`/`scan` at a single `(x, y)`
      position, return no position axis, as multislice does. Before, the result kept a length-1 position
      axis, except for pixelated detectors on the default lazy path, so eager and lazy results disagreed;
      code that indexed that axis must drop the index. `scan(scan=None)` is a full `GridScan` and is
      unchanged
    - Elastic PRISM with a potential that has more than one exit plane: `SMatrix.build`, `reduce` and
      `scan` (eager and lazy) carry an exit-plane axis, placed after the potential ensemble axes as in
      multislice, instead of raising a broadcast or axes-metadata error. `upsample=True` with more than
      one exit plane raises `NotImplementedError`
    - Eager PRISM scans with a `WavesDetector` over `FrozenPhonons(ensemble_mean=True)` keep the exit
      waves of every configuration, as multislice and lazy PRISM do, instead of averaging them
    - Lazy and eager `SMatrix.transition_potential_scan` with `upsample=True` no longer compute the
      compressed S-matrix, so frozen phonons and several exit planes work; the dummy probes of an
      upsampled elastic scan size a default `PixelatedDetector` and `FlexibleAnnularDetector` from the
      downsampled grid on non-square grids
- Exports of reciprocal-space `Waves` and of `DiffractionPatterns(fftshift=False)` on axes that match the data,
  and the `to_quantem()` origin ([PR #572](https://github.com/abTEM/abTEM/pull/572))
    - **Behaviour change:** `to_data_array()`, `to_hyperspy()` and `to_quantem()` of a `Waves` with
      `reciprocal_space=True` give fftshifted data on `kx`/`ky` axes in 1/Å, where they gave the unshifted
      coefficients on real-space `x`/`y` axes in Å. The `to_quantem` dataset name is `"DiffractionPatterns"`.
      The waves' own `axes_metadata` and `to_zarr()` are unchanged
    - **Behaviour change:** the same exports of a `DiffractionPatterns` with `fftshift=False` give a shifted
      copy, so the data match the centred axes and the `DataArray` coordinates increase. Selection by
      coordinate value is unchanged; positional indexing is not. Data that are already centred need
      `fftshift=True`, or the exports shift them
    - **Behaviour change:** `to_quantem()` writes each axis's offset as its quantem `origin`, where it wrote 0,
      so a centred diffraction pattern has its zero frequency at k = 0, and scan axes, the radial and azimuthal
      axes of `PolarMeasurements` and offset axes cropped away from index 0 keep their offsets
    - `to_quantem()` of reciprocal-space `Waves` and of `DiffractionPatterns(fftshift=False)` leaves a lazy
      object lazy
- Core-loss PRISM detector outputs and frames
  ([PR #573](https://github.com/abTEM/abTEM/pull/573)):
    - **Behaviour change:** Core-loss PRISM at `interpolation=1` returns real-space outputs
      (`WavesDetector`, `PixelatedDetector(reciprocal_space=False)`) in the cell frame, as core-loss
      multislice and elastic PRISM do. Previously each position was rolled by half the window minus its
      pixel, so the image of a position did not sit at that position. Outputs in reciprocal space are
      unchanged, and so are those at `interpolation > 1`
    - **Behaviour change:** The results of the eager core-loss PRISM scan over a static potential carry
      `semiangle_cutoff` and `base_tilt_x`/`base_tilt_y` in their metadata, as the lazy and ensemble
      results and core-loss multislice do. `block_direct()` of such a diffraction pattern blocks the
      direct disk, where it blocked only the zero-angle pixel without them
    - Core-loss PRISM (`SMatrix.transition_potential_scan`, eager and lazy) with a downsampled (the
      default) or an upsampled S-matrix sizes the output of a `PixelatedDetector`, a
      `FlexibleAnnularDetector` and a `WavesDetector` from the waves the reduction detects instead of
      from the elastic probes. Eager scans over `FrozenPhonons` with a `PixelatedDetector` or
      `FlexibleAnnularDetector` no longer fail to broadcast, the shape a lazy scan declares equals the
      computed one, and a `WavesDetector` no longer raises `AttributeError: 'Waves' object has no
      attribute 'reduce_ensemble'`
- `DiffractionPatterns.interpolate` raised for `gpts=` (`TypeError`) and for two samplings
  (`ValueError: Invalid sampling.`). Both forms now work, and `gpts=` keeps the angular extent of the
  patterns. `PixelatedDetector(resample=(a, b))`, which raised the same `ValueError`, now resamples to two
  samplings ([PR #659](https://github.com/abTEM/abTEM/pull/659))
- `PixelatedDetector(resample=...)` with a sampling finer than that of the waves along either axis failed every
  scan (`Probe.scan`, `SMatrix.scan`, eager and lazy) with `ValueError: could not broadcast input array` when
  computed, except a lazy frozen-phonon scan and a lazy `detect`, which declared a smaller shape than they
  computed and raised nothing; with `max_angle=None` nothing failed. The same happened in a
  PRISM scan at `interpolation > 1` for a sampling coarser than that of the potential but finer than that of
  the reduced waves. Such samplings now give the patterns `DiffractionPatterns.interpolate` gives; samplings
  that worked before are unchanged ([PR #661](https://github.com/abTEM/abTEM/pull/661))
- **Behaviour change:** `DiffractionPatterns.interpolate`, and so `PixelatedDetector(resample=...)`,
  built the bilinear weights of float32 (and complex64) patterns from float32 frequencies, whose rounding
  grows with the pattern size: the results deviated from linear interpolation by about $1.4 \times 10^{-4}$ of their
  maximum at 2048 x 2048 pixels (random data; about $10^{-5}$ for a smooth probe pattern). The weights are now built in
  float64 and cast to the precision of the patterns, so float32 results are linear interpolation to float32
  rounding (about $2 \times 10^{-7}$) and change by up to that former deviation. Float64 results are
  unchanged ([PR #659](https://github.com/abTEM/abTEM/pull/659))
- `show()` of complex measurements (domain colouring) with a NaN pixel, or an infinite one on a linear scale, raised `ValueError: alpha must be
  between 0 and 1`, also with `vmin` and `vmax` given, and so did moving a shown ensemble to a member with
  a NaN. Pixels the amplitude norm masks (NaN, $\pm\infty$, and zero amplitude under a log scale, which was drawn
  opaque) are now transparent; the scaling and the alpha of every other pixel are unchanged ([PR #659](https://github.com/abTEM/abTEM/pull/659))
- `generate_slices`, `generate_chunked_slices` and `build` of every potential raise a `ValueError` for a slice
  range outside `0 <= first_slice <= last_slice <= len(potential)`; `CrystalPotential.generate_slices(first_slice=-1)`
  returned every slice, `CrystalPotential.generate_chunked_slices` repeated the crystal past its last slice, and the
  other potentials raised unrelated errors or returned no slices. A `last_slice` one past the end, which
  `CrystalPotential.generate_slices` and `ChargeDensityPotential.generate_slices` clamped and
  `PotentialArray.generate_chunked_slices` accepted, raises too ([PR #659](https://github.com/abTEM/abTEM/pull/659))
- A lazy frozen-phonon scan, PRISM scan (`SMatrix.scan`, `SMatrix.transition_potential_scan`) or `to_cpu()` of lazy waves from GPU or Metal work, and every result derived from one (`rechunk`, indexing, reductions, arithmetic, filters, ...), is computed with the synchronous scheduler, or on the dask-cuda client, also when it is held on the CPU (the detectors' default `to_cpu=True`, or `to_cpu()`) and the device is given per object while the global `device` is `"cpu"`. Before, these ran on dask's threaded scheduler, which the GPU and Metal backends cannot use. The lazy builds of `EBSD` (`build(lazy=True)`), `EBSDDetectorPattern` (`build(lazy=True)`, `scan(lazy=True)`) and `EBSDReferencePattern` (`build(lazy=True)`) follow the same rule. Their `SphericalPattern` results (`EBSDReferencePattern`, and `EBSD` with `BackscatterDetector(directions=...)`) always computed on dask's threaded scheduler, whatever the device; `SphericalPattern.compute` now follows the device of its graph: the synchronous scheduler, or the dask-cuda client, for GPU or Metal work, and with `dask.multi-gpu` set, more than one GPU and no client, it starts the dask-cuda cluster. A `scheduler=` passed to `compute()` is still used as given. Like `ArrayObject.compute`, `SphericalPattern.compute` now shows the progress bar set by `diagnostics.progress_bar` (`"tqdm"` by default) and returns the profilers when `profiler=True` is passed ([PR #659](https://github.com/abTEM/abTEM/pull/659), [PR #661](https://github.com/abTEM/abTEM/pull/661))
    - **Behaviour change:** the default `SMatrix.scan` on CUDA, and `SMatrix.transition_potential_scan` and `upsample=True` scans on any accelerator, run one task per S-matrix ensemble member, and those tasks return host measurements, so no layer of the graph holds a device array. They computed on the threaded scheduler, which keeps every member's S-matrix on the GPU at once, and now use the synchronous scheduler (or the dask-cuda client). On one A100 80 GB, with 4, 6 and 12 members of 0.09, 1.44 and 3.46 GB of S-matrix, the device memory peaked at 4.5, 23.6 and 71.8 GB with the threaded scheduler and at 1.6, 5.0 and 7.6 GB with the synchronous one, and the threaded run took 7-17 % longer; the results are bit-identical. A scheduler passed to `compute` is still used as given. Under a distributed client that is not a single-threaded dask-cuda client, these scans now run on the synchronous scheduler in the client process when the device is GPU or Metal, where the client ran them before, as for other GPU results. On CUDA with `dask.multi-gpu` set, more than one GPU and no client, they start the dask-cuda cluster
- Monte Carlo plasmons: `MonteCarloPlasmons.draw_events` runs again, where it raised `TypeError` because
  `PlasmonScatteringEvents` was abstract ([PR #617](https://github.com/abTEM/abTEM/pull/617))
    - **Behaviour change:** the combined deflection of several plasmon excitations is the 2D vector sum of
      the individual deflections, where the polar angles were summed and the sum was also used as the
      azimuth
    - The `CoreLoss.local_potential` docstring gives `max_angle` in mrad, not degrees
- `BlochWaves` with a `g_max` above half the structure factor's runs, with the couplings between beams
  more than that g_max apart set to zero as its warning says, where building the structure matrix raised
  `ValueError: invalid entry in coordinates array` ([PR #635](https://github.com/abTEM/abTEM/pull/635))
- `DiffractionPatterns.index_diffraction_spots` with one orientation matrix per member (for example
  `(n, 3, 3)` matrices for `n` patterns, or `(n, 1, 3, 3)` for a rotation series with a second ensemble
  axis) raised a bare `AssertionError` for eager patterns, and for lazy patterns with more than one member
  per chunk along an axis on which the matrices vary. Each member is now indexed with its own matrix,
  also together with the energies of an energy ensemble. Matrices with more members than the patterns
  along an axis, which also failed before, raise a `ValueError` ([PR #660](https://github.com/abTEM/abTEM/pull/660))
- `Visualization.set_value_limits` with a new `vmin` and an unchanged `vmax` left the colorbar, and for
  indexed diffraction patterns the spot radii, on the old limits
- `==` and `!=` no longer guess that lazy objects are equal ([issue #413](https://github.com/abTEM/abTEM/issues/413)).
  A dask array never counted as a difference, so lazy `ArrayObject`s compared equal to each other regardless of
  their array content, lazy zeros equal to lazy ones
    - **Behaviour change:** comparing objects whose content is lazy on either side raises
      `abtem.core.utils.LazyComparisonError`, a `TypeError` subclass that asks for computed objects, so user
      code that did `lazy_a == lazy_b` now raises. It is raised only when no attribute differs: objects that
      differ in an eager attribute, or whose lazy arrays differ in shape, compare unequal whatever their order of
      attributes. Eager objects compare as before, and objects that hold the very same dask array (the same
      object, or an array with the same name, as in a `copy()`) still compare equal. A `GPAWPotential` holds a
      `.gpw` path as a lazy read keyed by the resolved path, so two potentials read from the same file compare
      equal without reading it, and two read from different files raise. A relative `.gpw` path is now resolved
      when the potential is created, so a lazy read uses the working directory of that moment, not of the later
      computation
- `compute()` on a `TransitionPotentialArray` read from zarr or built lazily no longer leaves the local
  potential that site filtering reads (`absolute_threshold`, `filter_sites`, and through them
  `scatter(threshold=)`, `generate_scattered_waves` and multislice site filtering) lazy. The computed object kept
  reading its source: `absolute_threshold` ran the graph again on every call, followed a store that was
  overwritten, and returned `0.0` (site filtering off) once the store was deleted, and `to_cpu()` could return a
  lazy object
    - **Behaviour change:** after `tp.array = new`, `absolute_threshold` and the site filtering built on it use the
      local potential of `new`, where they kept using that of the old array. `local_potential()` itself
      recomputes from the array and is unchanged
    - `IndexedDiffractionPatterns` no longer keeps a second reference to its array, which `compute()` left lazy
- `==` and `!=` on an object that holds another abTEM object use that object's own comparison, where the holder
  judged it by the generic rule and skipped any check the object's class adds (the slice index of
  `SliceIndexedAtoms`). The verdict no longer depends on the order of the held objects: a holder of a
  `PotentialArray` compared with a holder of an equal-array `TransmissionFunction` was equal one way round and
  unequal the other, and is unequal both ways, as the two objects are on their own. An error that the held
  object's comparison raises (`TypeError`, `ValueError`, `KeyError`) escapes `==` and `!=` when the object is an
  attribute itself; held in a list, tuple or dict it still makes the holder unequal, and a lazy comparison is
  still deferred
- `==` and `!=` of abTEM objects holding Metal arrays, or a Metal and a host array, whose shapes differ are `False`
  in both orders, as on the host. Objects holding arrays of shapes `(3, 4)` and `(5, 4)`, which do not broadcast, raised
  `RuntimeError` when both arrays were on Metal, or when the Metal one was on the right
    - **Behaviour change:** objects holding a host array and a Metal array of equal content compare equal in both orders. With the
      host array on the left they compared unequal, because the Metal array layer had no `np.equal`, which it now
      maps to `torch.eq`; with the Metal array on the left they compared equal
- `==` and `!=` compare integers exactly, where `np.allclose`'s relative tolerance took seeds a few parts per
  million apart as equal, so `FrozenPhonons`, `Potential`, `CrystalPotential` and noise transforms that draw
  different random numbers, and the `SMatrix` or `MultisliceTransform` that holds them, no longer compare equal
    - **Behaviour change:** integer attributes (seeds, but also counts, sizes and an `energy` given as an integer)
      that differ by a small relative amount compare unequal. An integer against a float, and floats, keep the
      tolerance, so `energy=100_000` still equals `energy=100e3`
- `==` and `!=` compare the shapes of numbers, tuples, lists and arrays as well as their values, where broadcasting
  made `(5,)` equal to `(5, 5)` and an empty sequence equal to anything, so a `FrozenPhonons` of one configuration
  and one of two with the same seed, and `NoiseTransform`s with seeds `(5,)` and `(5, 5)`, no longer compare equal
    - **Behaviour change:** a number and a one-element sequence of it compare unequal, so
      `Probe(semiangle_cutoff=20) != Probe(semiangle_cutoff=[20])`, whose `[20]` adds a length-1 ensemble axis. It
      was equal one way round. The energy of a `PlaneWave` or `Probe` is the exception: a one-value list is stored
      as its value, so `energy=100e3` and `energy=[100e3]` compare equal both ways
- `==` and `!=` on an object that holds a list or tuple of abTEM array objects (`Images`, `Waves`, ...) no longer
  raise `RuntimeError: too many indices for array`: not for equal lists, lists of different lengths or shapes, nested
  lists, or such a list against a NumPy array. `==` on the list decides, so a list does not equal a tuple of the
  same objects and the numbers in it compare exactly. No abTEM class compares such a list with `==`; a subclass
  that does can now be compared
- A `StructureFactorArray` accepts its Miller indices and cell as any array-like, lists included, so one built from
  lists or read from zarr works with `BlochWaves`, `g_vec` and `get_projected_potential`. The Miller indices are stored
  as an integer array and the cell as a `Cell`, and a `StructureFactor` stores its Miller indices the same way
- An `SMatrixArray` read from zarr keeps the dtype of the wave vectors it was written with and reduces to the same
  waves as the S-matrix that was written, where they were read as float32. The dtype is stored in the
  zarr attributes as `wave_vectors_dtype`; a file without it holds float64 values and reads as float64, unchanged
    - **Behaviour change:** an `SMatrixArray` file written by this version cannot be read by an earlier version, which
      raises `TypeError` for the unexpected `wave_vectors_dtype` argument. Files written by earlier versions read
      with float64 wave vectors, the values they hold
- `RealSpaceMultislice(order=n)` for `n` of 4 or more uses the binomial coefficients of the Taylor series of the
  forward wavenumber, $K(\sqrt{1 + 2C/K} - 1)$ with $K = 2\pi/\lambda$ and $C$ the slice operator, in both
  expansion scopes. The coefficients of the operator powers were geometric, $-1/(2K), 1/(2K^2), -1/(2K^3), \dots$,
  which agree with the binomial ones, $-1/(2K), 1/(2K^2), -5/(8K^3), 7/(8K^4), \dots$, through order 3 only, so
  raising the order past 3 stopped improving the result and the series converged to $C(2K + C)/(2(K + C))$ instead
  of the square root. For a 300 mrad plane wave at 30 keV in vacuum, the error of the phase advance per ångström
  stalled at $4.7 \times 10^{-5}$ rad from order 5 on; it now falls to $6 \times 10^{-8}$ rad at order 6.
  **Behaviour change:** results at `order` 4 and higher change; orders 1 to 3, and the default `order=1`, are unchanged
- `PixelatedDetector(max_angle=...)` raises a `ValueError` for a number of 0 or below. A `max_angle` of 0 was declared
  as the uncropped pattern and detected as the few central pixels, so every scan raised
  `ValueError: could not broadcast input array`; a negative number gave only the few central pixels, without an error.
  **Behaviour change:** both now raise at construction with a clear message, so a negative `max_angle`, which used to
  run, no longer does; `None`, `'cutoff'`, `'valid'` and `'full'` are unchanged
- `SMatrix.reduce(lazy=False)` and `SMatrix.scan(lazy=False)` honour `max_batch_multislice`: the plane waves of the
  S-matrix are propagated in batches of that size, as `SMatrix.build(lazy=False, max_batch=...)` does, where the
  eager reduction always used the `'auto'` batch. The same holds for a lazy reduction with
  `disable_s_matrix_chunks=True` (the default on a GPU and with `upsample=True`). The default `'auto'` batch is
  unchanged. A smaller batch bounds the memory of the propagation but generates the slices of a streamed potential once
  per batch. The `max_batch_multislice` docstrings describe the batch of plane waves rather than the Dask chunks.
  **Behaviour change:** (i) a lazy reduction with `disable_s_matrix_chunks=True` (the default on a GPU) and any call
  with `upsample=True` now batch the plane waves when a caller passes `max_batch_multislice`, which they ignored
  before; (ii) `max_batch_multislice=None` or a NumPy integer, which these paths and the eager reduction ignored,
  now raise `ValueError: limit must be an integer or a string`, as the lazy reduction in chunks already did
- Spline interpolation on CuPy 14.1 and later of float32 or complex64 data returned the wrong value for a
  coordinate within half a float32 spacing below a grid node, as the positions of `interpolate_line` often are:
  cupyx took the starting index from the float32-rounded coordinate and the weights from the float64 one. For
  `order >= 2` the result was the value at the next grid node; for `order=1` it was extrapolated linearly from
  the next segment, off by at most the distance to the node times a second difference. This affected
  `Images.interpolate(method="spline")`, `interpolate_line` and `interpolate_line_at_position` of `Images` and
  `DiffractionPatterns` (so also `Probe.profiles` and `momentum_resolved_spectrum` with a
  `SpectralSlitDetector`), and `RealSpaceLineProfiles.interpolate` and `ReciprocalSpaceLineProfiles.interpolate`.
  On CuPy, the prefilter, the index and the weights are now computed in double precision and the sum in the
  precision of the data, so the results agree with the NumPy results to float32 rounding. On earlier CuPy
  versions the results change by float32 rounding only. **Behaviour change:** at the default float32 precision,
  the pixel positions of the line in `interpolate_line` and `interpolate_line_at_position` were Å values
  rounded to float32 (by up to 3.8e-5 pixels at 0.1 Å sampling near 100 Å). On NumPy and CuPy they are now built
  in float64 (`LineScan.get_positions` takes an optional `dtype`, by default the configured precision as before),
  which changes the values of these functions and of what builds on them (`Probe.profiles`,
  `momentum_resolved_spectrum`) slightly, by 5e-6 to 4e-5 of the maximum for random data in the cases checked;
  at float64 precision they are unchanged. Metal keeps float32 pixel positions, so its line values shift by
  float32 noise (up to 7e-5 of the maximum in the cases checked) without becoming more accurate. The results of
  `Images.interpolate`, `RealSpaceLineProfiles.interpolate` and `ReciprocalSpaceLineProfiles.interpolate` on
  NumPy, Metal and float64 CuPy are unchanged
  ([PR #680](https://github.com/abTEM/abTEM/pull/680))
- `set_ensemble_axes_metadata` raises when the new axis does not fit the array (a `RuntimeError` for an ordinal axis
  of the wrong length) or contradicts its energy (a `ValueError`), and leaves the object's axes unchanged. It no
  longer writes into an axes list the object shares with its caller or with other objects, so a list read from
  `ensemble_axes_metadata` before the call keeps the old axes
    - **Behaviour change:** the call returned without an error and without changing anything for an axis of the
      wrong length, and installed a contradicting `EnergyAxis`
- `from_zarr` builds an object from the axes and metadata the file stores, and falls back to the stored constructor
  arguments only for the classes that cannot be built that way. A file whose axes do not fit its array raises
  instead of loading with other axes, and an error inside `from_array_and_metadata` is no longer hidden. Files
  written by abTEM 1.0.10 and 1.0.11 load to the same objects as before
- `ensure_cuda_cluster` raises a CUDA error from its device probe, where it started the cluster without the
  per-worker memory limit. Only "no CUDA device" (`cudaErrorNoDevice`, `hipErrorNoDevice`) still means no
  limit; every other error, an insufficient driver included, raises on every call
- **Behaviour change:** `ensure_cuda_cluster` divides the per-worker memory limit by the number of GPUs the
  cluster spans, the ones listed in `dask.multi-gpu-devices` when it is set, where it divided by every visible
  GPU. With 4 visible GPUs and two devices listed, the workers shared 42.5 % of the memory limit in total, and
  now share 85 %. More devices listed than visible, four listed with two visible, gave 170 %
- A GPU or Metal computation raises the error of an active dask client that cannot answer the scheduler query,
  where it ran on the synchronous scheduler instead. An asynchronous client inside its event loop, whose query
  returns a coroutine, is not used: the computation runs on the synchronous scheduler, where the check raised
  `TypeError`
- The GPU chunk and batch size estimates raise a CUDA error from their memory probe, where they fell back to
  `dask.chunk-size-gpu`. They still use that setting when CuPy is not installed or sees no device
- `natural_neighbor_weights` falls back to nearest-parent weights only for degenerate (collinear or coincident)
  parent beams; any other error from the triangulation is raised
- `shrink_cell` works under `python -O`
    - **Behaviour change:** an `Atoms` object without atoms raises `ValueError`, where it returned an empty
      `Atoms` with a zero cell (and did not return under `python -O`)
- The Miller-index labels of an indexed diffraction-pattern plot delegate only the methods of matplotlib's
  `Annotation`: `hasattr`, `getattr` with a default and `copy.deepcopy` work on them, and any other name raises
  `AttributeError`
- The warning of the GPAW all-electron fallback names the assertion that failed (its source line, message and
  location), where it reported a convergence failure for any assertion
- Indexing an ensemble axis with a step, a negative start or stop, a reversed slice or an index array keeps the
  coordinates of the selected members. The axis kept the unsliced offset and sampling, so `dp[::2, ::2]` of a
  4D-STEM scan reported the full scan's sampling, and the images derived from it half their true size. A
  partial slice of a `ReciprocalSpaceAxis` with `fftshift=False` kept the class, whose coordinates for the
  shorter length are not those of the selected members of an axis stored in `ifftshift` order
  ([PR #696](https://github.com/abTEM/abTEM/pull/696))
    - **Behaviour change:** a reversed slice of a scan axis (`dp[::-1]`), or an index array whose members decrease
      evenly, lists the same positions from the last. The axis stays a scan axis, with the first selected position as
      its offset and a negative sampling. Before, `dp[::-1]` reversed the data and kept the axes, so its reductions
      were mirrored. Reductions of a scan to images or line profiles return the positions in increasing order, with
      a positive sampling, so `dp[::-1]` and `dp` give the same images: `integrate_radial`, `center_of_mass`,
      `integrated_center_of_mass`, `PolarMeasurements.integrate`, `differentials` and `to_image_ensemble`, and the
      detectors that reduce the scan of waves (`AnnularDetector` and the spectral detectors), `multislice` included.
      Every other output keeps the scan in the order it was indexed, whatever else the transform returns: the
      detectors that keep the scan as ensemble axes (`PixelatedDetector`, `FlexibleAnnularDetector`,
      `SegmentedDetector`, `WavesDetector`), alone or next to a reducing detector in one `multislice`, the transforms
      of waves (`apply_ctf`, `multislice` exit waves), and the operations on measurements (the source-size filters,
      `poisson_noise`). The filters and `poisson_noise` with `dose_per_area` use the distance between neighbouring
      positions. A scan of waves that are already scanned (`Waves.scan`) puts its own positions in increasing order
      and keeps the scan of the waves as it was indexed. A single position selected through a reversal
      (`dp[::-1][:1]`, `dp[3:2:-1]`) has a positive sampling and is not a reversed scan.
      A reversed slice of another linear axis, and an index array on one, give a `NonLinearAxis` with the selected
      coordinates, and so do a slice with a step other than one of a `ReciprocalSpaceAxis` and any slice of one with
      `fftshift=False` that does not select every member. On a scan axis, an index array whose members are evenly
      spaced is the equivalent slice (`dp[[0, 2, 4]]` is `dp[0:5:2]`) and keeps the scan axis. Any other index array
      gives a `NonLinearAxis` there too, so the axis is no longer a scan axis: reductions over it return line
      profiles instead of `Images` for a 2D scan, and a `MeasurementsEnsemble` instead of line profiles for a 1D
      scan; `integrated_center_of_mass`, the source-size filters (`gaussian_source_size`, `lorentzian_source_size`,
      `voigtian_source_size` and `pseudo_voigtian_source_size`, of diffraction patterns and of polar measurements)
      and `poisson_noise` with `dose_per_area` raise when one of the two scan axes was indexed so; and a reduction of
      `dp[:, [1, 2, 4]]` puts the indexed axis first. Outer indexing of linear ensemble axes
      (`np.ix_`), or any index array of more than one dimension on one, raises `IndexError`.
- **Behaviour change:** `abtem.stack` and `abtem.concatenate` raise a `ValueError` when the members have a different
  number of axes (naming both numbers) or different axes (another part of a scan, a different offset or sampling, a
  reversed scan), except the axis `concatenate` joins. The message names the first differing axis, the fields that
  differ and both values (for example `offset 0.25 vs 2.25`). They gave every member the axes of the first one, so
  the others silently got its coordinates. The `RuntimeError` of `concatenate` for an axis that cannot be joined now
  carries a message
- `get_items(index, keepdims=True)` with a negative integer index returns the member counted from the end of the axis,
  and an index out of range raises `IndexError`. It returned an empty array and an empty axis. A numpy integer index
  (`np.int64(2)`) keeps a length-1 axis like an `int`; it returned an array without the ensemble axis
- `LinearAxis[i]` raises `TypeError` for a negative integer instead of returning an axis with the wrong offset
- Lazy arrays on the Metal (torch) backend can be indexed with a list or a boolean mask along a chunked axis
  (`numpy.take` is implemented), and `PolarMeasurements.to_image_ensemble` works on an eager measurement
  (`numpy.moveaxis` is implemented)
- `DiffractionPatterns.index_diffraction_spots` drops extra leading axes of length 1 of the orientation matrices
  beyond the ensemble axes of the patterns, for eager and lazy patterns alike. Lazy patterns failed with an error of
  dask for these, and eager patterns were indexed with some of these matrices and raised an `AssertionError` for
  others. Patterns of ensemble shape `(4, 3)` with matrices of ensemble shape `(1, 4, 1)` were indexed with the wrong
  matrices (9 of 12 members); they now equal the `(4, 1)` call
- **Behaviour change:** `DiffractionPatterns.index_diffraction_spots` raises a `ValueError` for orientation matrices
  with extra axes longer than 1 (an `AssertionError` for eager patterns and an error of dask for lazy ones before),
  and for extra axes of length 1 that are not leading. Eager patterns of ensemble shape `(3,)` with matrices of
  ensemble shape `(3, 1)` or `(3, 1, 1)`, and `(4, 3)` with `(4, 1, 1)` or `(4, 1, 1, 1)`, for example, were indexed
  with the right matrices
- The multi-GPU run of `tools/gpu/run_gpu_tests.sh` (`ABTEM_CI_MULTIGPU`) runs `test/test_multigpu.py` as its own
  pytest call, which fails when no test passes or any is skipped, where a single pass anywhere was enough: the multigpu
  test in `test/test_measure.py` needs only 2 GPUs, so a broken `dask-cuda` import ended green with one pass and six
  skips. The other multigpu tests run in a second call that must return 0. A preflight checks that `dask_cuda` imports
  and that 2 GPUs are visible, and the managed venv installs `cuda-bindings>=12,<13` from PyPI, the line that matches
  `cupy-cuda12x`, instead of an unpinned `cuda-bindings` from NVIDIA's package index. **Behaviour change:**
  `ABTEM_CI_MULTIGPU` is enabled only by `1`; `0` and empty disable it, and any other value, such as `yes` or `true`,
  fails the run at the start. Before, any non-empty value, `0` included, enabled it ([PR #708](https://github.com/abTEM/abTEM/pull/708))
- `show(logscale=True, common_color_scale=True)` of images with a zero pixel, or a member that is all zero, no longer
  raises `ValueError: Invalid vmin or vmax`, for real and complex images alike, and neither does `set_value_limits`
  with a lower limit of 0 on a log scale. The limits were written into the `LogNorm` unchanged, so a minimum of 0 was
  an invalid limit. When limits shared by all members have a lower limit of 0 or below on a log scale and a positive
  value exists, the lower limit is now the smallest positive value of the whole ensemble (the amplitude, for complex
  images), the same for every member. An ensemble with no positive value keeps its limits as before. **Behaviour
  change:** `set_logscale` applies the shared limits again to the new norm, so after a common colour scale
  `set_logscale(True)` keeps one lower limit for all members instead of each member's own, and `set_logscale(False)`
  restores the shared lower limit instead of keeping the logarithmic one
- Setting both `ABTEM_<SECTION>` and `ABTEM_<SECTION>__<KEY>` (for example `ABTEM_DIAGNOSTICS=1` with
  `ABTEM_DIAGNOSTICS__TASK_PROGRESS=1`), or their deprecated `DASK_` forms, no longer raises `TypeError` at
  `import abtem` or drops the key, depending on the order of the environment. **Behaviour change:** the variable of the
  key wins, whatever the order, and the variable of the section is ignored with a `UserWarning` that names both; a
  section given as a dict (`ABTEM_DIAGNOSTICS="{'task-progress': False}"`) is kept, with the key overridden
- `LineScan` and `GridScan` raise `ValueError: gpts must be greater than 0` when constructed with a number of
  positions below 1, and `LineScan.gpts` and `GridScan.gpts` when set to a number below 1. A scan with zero positions
  was accepted and failed later, far from the cause: with a `ZeroDivisionError` in the chunking of a lazy run, or with a
  `RuntimeError` about the axes metadata of an eager one. **Behaviour change:** `LineScan(gpts=0, sampling=...)` raises
  too; it used to let the sampling decide the number of positions
- Bloch waves on a ROCm GPU (`solver="eigh"`, and `solver="auto"` below the size at which it takes the band solver) raised
  `CUSOLVERError: rocblas_status_not_implemented`: the HIP binding of CuPy has no `syevd`, which the in-place solve called
  directly. On ROCm the structure matrix is now solved by `cupy.linalg.eigh`, which copies it and is slow at
  1000 beams and more (60.8 s for 2000 beams on an MI250X), where a `UserWarning` says so once; on CUDA and on the CPU the in-place solve is unchanged ([PR #714](https://github.com/abTEM/abTEM/pull/714))
- `==` compares a list, tuple or dict holding arrays or `dask.delayed` values item by item, by the same rules as
  attributes. An object holding one, such as a `GPAWPotential` from a list of `.gpw` paths and any `CrystalPotential`,
  `SMatrix` or multislice transform holding it, never equalled its own copy. A list, tuple or dict of numbers and
  arrays now compares the same whatever the order of its items, and a difference after a lazy item is found.
  **Behaviour change:** a list or tuple of abTEM objects equals a tuple or list of the same objects, and numbers in it
  compare to the tolerance of `np.allclose` (integers exactly), where `==` on the container decided before. The
  numbers of a dict, such as a probe's aberration coefficients, compare to the same tolerance, as a number attribute
  does; they compared exactly. **Behaviour change:** an error raised by an abTEM object's own `==` while such a
  container is compared now escapes, as it already does for an object held directly; before, the container read as
  different. `==` between objects holding lists of delayed values with different keys, such as
  `GPAWPotential(["a.gpw", "b.gpw"])` and `GPAWPotential(["a.gpw", "c.gpw"])`, raises `LazyComparisonError` (a
  `TypeError`) instead of returning `False`, as for a held dask array of another name
- A `GPAWPotential` from GPAW calculators (one, or a list) equals its copy and one built from the same calculators; it
  compared by identity. A `_DummyGPAW` compares by value, leaving out its grid descriptor and comparing the mode and
  exchange-correlation functional by their `todict()` settings; its dask token, but not that of a `GPAWPotential`,
  changes
- `==` between objects holding a list with a measurement ensemble that has only ensemble axes (from `integrate_radial`
  over a non-linear axis) and `None` or another object returns `False` instead of raising `NotImplementedError`
- A detector, `apply_ctf` or another transform of lazy waves whose scan axis is sliced to no positions (`waves[2:2]`)
  returns an empty result, as for eager waves, instead of raising `TypeError: ScanAxis does not support a negative or
  empty slice`
- An FFT under `fft: fftw` of an empty array, such as the multislice of waves sliced to no scan positions
  (`waves[2:2]`), or of an aligned view with a length-1 axis made with `None`, no longer raises
  `ValueError: Invalid input striding` in some runs; the array is copied to the layout the FFTW plans are made for
- An FFT of an empty array on CuPy, or on torch 2.14 on the CPU (the Metal layer's emulation), no longer raises
  `ValueError: Invalid number of FFT data points (0)` or a oneMKL DFTI error; the result is empty, with the input's
  shape and the transform's complex dtype
- On Metal, the truth value of an array of more than one element raises NumPy's `ValueError` instead of torch's
  `RuntimeError`, and that of an empty one follows NumPy (it raises from NumPy 2.2), so `==` between objects holding a
  list, tuple or dict of Metal arrays compares them item by item instead of raising
- Real-space multislice on the CPU aborted the whole process on macOS (`Numba workqueue threading layer is terminating: Concurrent access has been detected`) as soon as dask ran its Laplacian stencil from several threads, with every numba installation that has neither TBB nor OpenMP; the launches of the stencil now take turns under that layer and stay concurrent under the others ([#713](https://github.com/abTEM/abTEM/pull/713)).
- The GPU Laplacian stencil of `RealSpaceMultislice` returns an empty result for a batch of 0 instead of launching a kernel with a grid of depth 0, which CUDA rejects: lazy waves sliced to no positions with `expansion_scope="full"` and `return_backscattered=True` ([#713](https://github.com/abTEM/abTEM/pull/713)).

Documentation:

- The commensurate grid and slicing of `Potential` documented in detail in the potentials walkthrough,
  including a worked example of the commensurability artifact they remove; cross-referenced from the convergence appendix
  (manual commensurate sampling) and the performance-tips appendix (fast FFT sizes)
- New tutorial on phonon-loss spectroscopy: energy-resolved frozen phonons, the decomposition into total, elastic
  and diffuse intensity, the momentum-resolved spectrum $S(q, E)$, the spectral detectors and detailed-balance
  thermal weighting
- Energy ensembles documented in the wave-function walkthrough, with an energy series added to the
  multislice walkthrough
- PRISM-EELS added to the core-loss tutorial, compared against the equivalent multislice scan
- The exact free-space propagator is documented in the multislice walkthrough and the real-space multislice
  tutorial, which now selects the paraxial propagator explicitly where it compares algorithms at equal order
- The installation page documents the optional pip extras (`gpaw`, `extra`, `all`) and why the GPU packages
  are not among them
- The `angular_spread` docstrings of `SpatialEnvelope` and `CTF` now state the 1/e width convention
  (`angular_spread = √2·σ`), matching `focal_spread`, and the `CTF` unit is corrected from Å to mrad
  ([PR #645](https://github.com/abTEM/abTEM/pull/645))
- The configuration reference is synchronized with the new and changed config keys
- The multiple-GPUs section of the parallelization walkthrough is expanded to cover the multi-GPU
  hardening fixes above, and the FFT plan-cache documentation is corrected to match the shipped `auto`
  default (it previously described a stale `0 MB` default that was never shipped)
- The `ArrayObject.apply_func` docstring states what the function receives: the array object (for a lazy
  one, each block as an eager array object with that block's ensemble axes metadata), and returns the new
  array; it said the function takes the array ([PR #659](https://github.com/abTEM/abTEM/pull/659))

Planned for this release (not yet merged):

- Support for skewed pixels (non-orthogonal x,y,z cell axes) ([PR #282](https://github.com/abTEM/abTEM/pull/282))
- Radially variable detector sensitivity ([PR #283](https://github.com/abTEM/abTEM/pull/283))
- Plasmons: fast `PhaseScramblePlasmons` for multislice and PRISM, and `MonteCarloPlasmons` for Bloch wave

## 1.0.12

A bugfix release on top of 1.0.11 with fixes ported from `dev`; no features, and no default changes beyond the fixes below. A few fixes add a keyword (`correct_surfaces`, `normalize`, `logscale`).
It also includes fixes from before 1.0.11 that the 1.0.11 port missed, among them [#563](https://github.com/abTEM/abTEM/pull/563), [#524](https://github.com/abTEM/abTEM/pull/524) and [#460](https://github.com/abTEM/abTEM/pull/460).

### Fixed: results that change

Magnitudes are from small test systems and vary with the data.

**PRISM**
- Potentials with several exit planes work in scans and reductions, and results have multislice's shape and agree with it to float32 round-off ([#563](https://github.com/abTEM/abTEM/pull/563), fixes [#398](https://github.com/abTEM/abTEM/issues/398)). Eager frozen-phonon runs with a waves detector return every configuration.
- The default band limit is that of the full grid, so patterns, radial bins and automatic outer angles match multislice (38×38 pixels instead of 26×22 in one example) ([#656](https://github.com/abTEM/abTEM/pull/656)).
- Eager reductions honour `max_batch_multislice`, and automatic batch sizes count exit planes, detector outputs and the crop box; chunks were up to 6× the configured size ([#678](https://github.com/abTEM/abTEM/pull/678), [#649](https://github.com/abTEM/abTEM/pull/649)).

**Potentials and multislice**
- An unseeded `CrystalPotential` is one crystal per simulation instead of a new frozen-phonon mosaic for every chunk ([#524](https://github.com/abTEM/abTEM/pull/524)). Pass seeds for independent crystals.
- Real-space multislice applies the beam tilt (tilted waves were propagated as untilted), and its series is correct from order 4 (order-6 error 4.7e-5 → 6.1e-8) ([#628](https://github.com/abTEM/abTEM/pull/628), [#678](https://github.com/abTEM/abTEM/pull/678)).
- Double-channel core-loss scans of frozen-phonon potentials no longer use another slice's transmission function; runs differed by up to 11 % of the maximum ([#578](https://github.com/abTEM/abTEM/pull/578)).
- Monte Carlo plasmon deflections add as 2D vectors ([#617](https://github.com/abTEM/abTEM/pull/617)).

**Measurements**
- Lazy waves and measurements chunked along the grid give the eager result instead of errors of order 1, a wrong shape or an exception ([#651](https://github.com/abTEM/abTEM/pull/651)).
- Interpolation of diffraction patterns, resampling detectors and line profiles are accurate to the precision of the data: float32 was off by up to 1.4e-4 of the maximum, float64 by 8e-5, and on CuPy float32 data could jump to the wrong node by up to 0.9 of the maximum ([#651](https://github.com/abTEM/abTEM/pull/651), [#659](https://github.com/abTEM/abTEM/pull/659), [#680](https://github.com/abTEM/abTEM/pull/680)).
- `azimuthal_average` with step weighting compares the radii with the bin centres in float64 on every array module. On CuPy before 14.0 the comparison ran in float32 and pixels on a bin edge fell into the neighbouring bin: half of the bins of a test pattern changed, by up to 4.4 % of the maximum. CPU results and results on CuPy from 14.0 do not change.
- Indexing a linear ensemble axis gives the right offset and sampling; a strided scan reported half its sampling ([#696](https://github.com/abTEM/abTEM/pull/696)). A scan axis indexed out of order keeps the coordinates of its first members, as in 1.0.11.
- The quantem export writes the offset of each axis as its origin (it wrote 0, which misplaced centred frequency axes and offset scans); unshifted diffraction patterns keep origin 0, as their data start at zero frequency, in the hyperspy export too.
- The hyperspy export passes the axes in the order of the data, and conversion from polar measurements keeps float64 ([#651](https://github.com/abTEM/abTEM/pull/651)).
- Plots with an overlaid axis ahead of an indexed one drew the wrong lines ([#624](https://github.com/abTEM/abTEM/pull/624)); a change of the lower colour limit updates the colorbar, and `compute()` refreshes derived state ([#669](https://github.com/abTEM/abTEM/pull/669)).
- Slice and grid-point counts are rounded as intended when the step divides the depth or extent exactly: 10.8 Å at 0.3 Å gave 37 slices instead of 36 ([#564](https://github.com/abTEM/abTEM/pull/564)).
- The quadrature integral tables are made for the sampling they are used at: a finite-projection potential rebuilt at another grid was up to 46 % of the maximum off ([#392](https://github.com/abTEM/abTEM/pull/392)).
- Float64 PRISM builds its plane waves in double precision instead of carrying single-precision round-off ([#586](https://github.com/abTEM/abTEM/pull/586)).
- Rotating Bloch waves that are already rotated continues the rotation instead of replacing it ([#695](https://github.com/abTEM/abTEM/pull/695)).
- Poisson noise needs exactly one dose argument (it gave a NaN dose), and scan noise keeps labels and units ([#695](https://github.com/abTEM/abTEM/pull/695)).
- Bloch waves honour site occupancy and select a beam whose excitation error equals the maximum ([#695](https://github.com/abTEM/abTEM/pull/695)).
- Normalized and downsampled waves keep their normalization: diffraction patterns of a downsampled probe summed to (N_new/N_old)², for example 0.196 instead of 1 ([#695](https://github.com/abTEM/abTEM/pull/695)).

### Fixed: errors

- Detectors and apertures: hard apertures with a cutoff ensemble ([#647](https://github.com/abTEM/abTEM/pull/647)), plotting an annular detector ([#677](https://github.com/abTEM/abTEM/pull/677)), resampling finer than the waves ([#661](https://github.com/abTEM/abTEM/pull/661)).
- Measurements: interpolation to a given grid or two samplings ([#659](https://github.com/abTEM/abTEM/pull/659)), domain colouring with NaN, now drawn transparent ([#659](https://github.com/abTEM/abTEM/pull/659)), integer patterns, out-of-order indexing of a linear ensemble axis other than a scan axis (the coordinates were those of the first members), and several smaller cases in `set_logscale`, depth profiles and rotated Bloch ensembles ([#695](https://github.com/abTEM/abTEM/pull/695)).
- Plotting: `show(logscale=True, common_color_scale=True)` of images with a zero pixel or an all-zero member raised at draw time; the shared lower limit is now the smallest positive value of the ensemble, also after `set_logscale` or `set_value_limits` ([#711](https://github.com/abTEM/abTEM/pull/711)). 1D ensembles, log-scale line profiles (one margin rule, and a warning when nothing is positive), `show(units=...)` of line profiles now converts the axis (and raises for units that cannot be converted, such as `mrad` without an energy, where 1.0.11 ignored the argument), and a clear error for an invalid `show_atoms` plane.
- `SMatrixArray.scan` raised for an unexpected keyword ([#318](https://github.com/abTEM/abTEM/pull/318)); the orientation matrices of `index_diffraction_spots` may again have leading axes of length 1 ([#696](https://github.com/abTEM/abTEM/pull/696)); NumPy integers work as `max_batch_multislice` ([#678](https://github.com/abTEM/abTEM/pull/678)); `LICENSE` is named correctly so the wheels contain it.
- Spot indexing with one orientation matrix per member ([#660](https://github.com/abTEM/abTEM/pull/660)); charge-density and GPAW potentials from frozen phonons, also with repeated cells (sigmas given per atom included) and chunks of several configurations ([#460](https://github.com/abTEM/abTEM/pull/460), [#695](https://github.com/abTEM/abTEM/pull/695)); PRISM with a CTF ensemble, exit planes and frozen phonons together.
- Transforms of lazy waves sliced to no scan positions (`waves[2:2]` followed by a detector or `apply_ctf`) raised `TypeError: ScanAxis does not support the negative or empty index`; they return an empty result. An FFTW transform of an empty array raised "Invalid input striding" in some runs, depending on whether the array happened to be aligned (the buffer is now copied unless its strides are those of a C-ordered buffer), and CuPy raised for an FFT of an empty array, which now returns an empty array ([#715](https://github.com/abTEM/abTEM/pull/715)).
- Real-space multislice on a GPU failed to compile the Laplacian stencil with current numba and llvmlite (`NvvmError: Unsupported intrinsic: llvm.copysign.f64`); the stencil is now a CuPy kernel, as on `dev`, which also runs on ROCm ([#376](https://github.com/abTEM/abTEM/pull/376)). The CPU stencil is unchanged.
- Real-space multislice on the CPU aborted the whole process on macOS (`Numba workqueue threading layer is terminating: Concurrent access has been detected`) as soon as dask ran its Laplacian stencil from several threads, with every numba installation that has neither TBB nor OpenMP; the launches of the stencil now take turns under that layer and stay concurrent under the others.
- Python: `shrink_cell` under `python -O` ([#688](https://github.com/abTEM/abTEM/pull/688)), and `import abtem` with a broken `mkl_fft` or GPAW ([#697](https://github.com/abTEM/abTEM/pull/697)).
- Docstrings of default slice thicknesses and the angular spread ([#695](https://github.com/abTEM/abTEM/pull/695), [#645](https://github.com/abTEM/abTEM/pull/645)).

### Changed: behaviour

- New errors instead of silently wrong results: non-positive maximum angles ([#678](https://github.com/abTEM/abTEM/pull/678)), stacking measurements with different axes ([#705](https://github.com/abTEM/abTEM/pull/705)), shrinking empty atoms or setting a misfitting ensemble axis ([#688](https://github.com/abTEM/abTEM/pull/688)), binning complex patterns ([#651](https://github.com/abTEM/abTEM/pull/651)).
- PRISM at a single position returns no position axis, as multislice does ([#563](https://github.com/abTEM/abTEM/pull/563)).
- The new keyword `correct_surfaces` of `CrystalPotential` computes the entrance and exit slices of a crystal of finite-projection potentials as in a slab; without it they are off by up to 50 % and 99 % in a periodic stack. It is off by default here, so results are unchanged, and on by default in 1.1; atoms near the entrance or exit plane give a warning ([#648](https://github.com/abTEM/abTEM/pull/648)).
- A `LineScan` or `GridScan` with fewer than one position, also a line of zero length given a sampling, raises a `ValueError` where it was accepted and a scan failed later (`Images.interpolate_line(gpts=0)` returned an empty profile) ([#711](https://github.com/abTEM/abTEM/pull/711)).
- `==` compares seeds and shapes exactly and no longer depends on operand order ([#670](https://github.com/abTEM/abTEM/pull/670)); it also tells different atoms apart (a potential with an atom moved by 1.2 Å compared equal).
- The `normalization` arguments of `downsample` and `BlochWaves.calculate_exit_waves` are deprecated; the latter takes `normalize` (default `False`), as plane waves do ([#695](https://github.com/abTEM/abTEM/pull/695)).

- The declared minimum versions of dependencies are raised to versions that work: `numpy` excludes 2.1.0 and 2.1.1, where lazy results computed in dask threads promote float32 arrays by value and differ from eager ones; `matplotlib>=3.8.4` and `dask>=2025.1.0`, since the declared minimums cannot be imported with NumPy 2 (matplotlib below 3.8.4 requires `numpy<2`; dask before 2025.1.0 does not defer to measurements as the right operand); `numba>=0.63.1` except on macOS, since 0.61.0 to 0.62.1 crash building a potential on a GPU (macOS has no CUDA); on Intel Macs numba is below 0.63, the last version with wheels there, so pip installs numba 0.62, llvmlite 0.45 and NumPy below 2.4.

### Known issues

- `RealSpaceMultislice(expansion_scope="full")` is not reliable yet. Its backscatter source is not linear in the incident wave, and unequal slice thicknesses add spurious reflections; the source is subtracted from the forward wave, so the transmitted wave is affected too, with or without `return_backscattered`. The backscattered waves (`return_backscattered=True`) are in addition back-propagated without their round-trip phase ([#685](https://github.com/abTEM/abTEM/pull/685), [#690](https://github.com/abTEM/abTEM/pull/690)). The fixes belong to a later release.

## 1.0.11

A bugfix release on top of 1.0.10 with fixes ported from `dev`; no features and no new defaults.
Plain potentials, plane-wave and probe multislice with default settings, ensembles of unweighted
parameters, zarr round trips and the configuration defaults are bit-identical to 1.0.10 at the
default float32 precision (checked on 66 scenarios).

### Fixed: results that change

Magnitudes are from small test systems and vary with the data.

**4D-STEM and measurements**
- Centre of mass and iCOM are divided by the captured intensity ([#417](https://github.com/abTEM/abTEM/pull/417)); an all-zero pattern gives NaN instead of 0.
- Default diffraction patterns are unshifted: their coordinates, `azimuthal_average`, `bandlimit` and centre of mass now agree with that ([#463](https://github.com/abTEM/abTEM/pull/463); azimuthal averages differ by up to 80 %).
- Radial bins are exactly `step_size` wide ([#469](https://github.com/abTEM/abTEM/pull/469); default ADF/HAADF move by 0.2 to 0.8 %, `radial_binning` by 13 to 33 %).
- A `FlexibleAnnularDetector` without `outer` follows the waves of each call, not the first ones it saw ([#434](https://github.com/abTEM/abTEM/pull/434)).
- `PolarMeasurements.integrate` azimuthal limits ([#459](https://github.com/abTEM/abTEM/pull/459)), rad/deg conversions ([#458](https://github.com/abTEM/abTEM/pull/458), off by 1e6), `depth_profile` and `Images.coordinates` ([#461](https://github.com/abTEM/abTEM/pull/461)), `interpolate_line` and `2 / images` ([#470](https://github.com/abTEM/abTEM/pull/470)), periodic spline interpolation ([#506](https://github.com/abTEM/abTEM/pull/506)).
- `AnnularDetector(offset=...)` is applied ([#324](https://github.com/abTEM/abTEM/pull/324)); `get_detector_region` returns percent as a float ([#283](https://github.com/abTEM/abTEM/pull/283)).
- `block_direct=True` blocks the whole bright-field disk instead of 1 mrad ([#484](https://github.com/abTEM/abTEM/pull/484)); `block_direct()` without cutoff blocks only the zero-angle pixel ([#556](https://github.com/abTEM/abTEM/pull/556)).
- Reciprocal-space waves measure like real-space ones ([#565](https://github.com/abTEM/abTEM/pull/565), [#566](https://github.com/abTEM/abTEM/pull/566)); lazy `gaussian_source_size` is periodic like the eager one ([#485](https://github.com/abTEM/abTEM/pull/485)); `integrate_gradient` takes the minimum per image ([#556](https://github.com/abTEM/abTEM/pull/556)).
- Seeded Poisson and scan noise give another realisation for the same seed ([#464](https://github.com/abTEM/abTEM/pull/464), [#475](https://github.com/abTEM/abTEM/pull/475)). Float32 stays float32 in transfer functions, `integrate_gradient` and `center_of_mass` ([#604](https://github.com/abTEM/abTEM/pull/604)).
- `PixelatedDetector(reciprocal_space=False)` has real-space axes, `WavesDetector(gpts=...)` declares the right shape, and `block_direct` no longer grows its metadata ([#499](https://github.com/abTEM/abTEM/pull/499)).

**PRISM**
- Aberrated `SMatrix.reduce`/`scan` match `Probe` ([#318](https://github.com/abTEM/abTEM/pull/318); 17 to 75 %). An eager frozen-phonon reduce is averaged like the lazy one ([#576](https://github.com/abTEM/abTEM/pull/576)), and eager `SMatrix.scan`/`reduce` reduce the `CTF` ensemble axes ([#466](https://github.com/abTEM/abTEM/pull/466)). PRISM no longer leaves its outer angle on the caller's detector ([#491](https://github.com/abTEM/abTEM/pull/491)).

**Potentials and atoms**
- `orthogonalize_cell` followed by `Potential` no longer drops atoms near cell faces ([#345](https://github.com/abTEM/abTEM/pull/345), [#390](https://github.com/abTEM/abTEM/pull/390), [#555](https://github.com/abTEM/abTEM/pull/555); wurtzite GaN lost 2 of 8 atoms, projected potential +33 %). Non-periodic cells keep displaced atoms ([#460](https://github.com/abTEM/abTEM/pull/460), [#555](https://github.com/abTEM/abTEM/pull/555)).
- `CrystalPotential` honours `first_slice`/`last_slice` ([#269](https://github.com/abTEM/abTEM/pull/269)); `GPAWPotential(repetitions=...)` was wrong by about 100 % ([#494](https://github.com/abTEM/abTEM/pull/494)); `GPAWParametrization` applies `charge` ([#329](https://github.com/abTEM/abTEM/pull/329)).
- GPAW and Bloch slices are integrated centred on their slices, which shifts each slice by dz/2 (5 % for GPAW, 17 to 30 % for Bloch; whole-cell sums unchanged) ([#574](https://github.com/abTEM/abTEM/pull/574)); `ChargeDensityPotential` slices are sampled at midpoints ([#472](https://github.com/abTEM/abTEM/pull/472)).
- IAM magnetic fields change by ~1e-6 and their slices are labelled `ÅT`, `Å²T` ([#543](https://github.com/abTEM/abTEM/pull/543)); `projection="finite"` with sigmas for only some elements dropped the others ([#480](https://github.com/abTEM/abTEM/pull/480)); the GPAW magnetic `real_space` projection ignored `first_slice` ([#544](https://github.com/abTEM/abTEM/pull/544)); `wrapped_crop_2d` outside the cell ([#389](https://github.com/abTEM/abTEM/pull/389)); eager multislice of potentials with two or more ensemble axes scrambled the results ([#333](https://github.com/abTEM/abTEM/pull/333)).

**Bloch waves**
- Non-centrosymmetric structures were computed for the negated structure ([#379](https://github.com/abTEM/abTEM/pull/379); wurtzite exit waves change by up to 1.27).
- The symmetrising metric is applied consistently ([#448](https://github.com/abTEM/abTEM/pull/448)): the eigendecomposition and matrix-exponential paths now agree to rounding. For Si at 100 keV, default intensities change by R = 1.5e-3 to 2.2e-3 on the zone axis and 3e-4 to 1.3e-3 at a 7° tilt (R = Σ|ΔI| / ΣI).
- Eager rotation ensembles ([#450](https://github.com/abTEM/abTEM/pull/450)), A/B/C centring ([#487](https://github.com/abTEM/abTEM/pull/487)) and CuPy scattering matrices ([#449](https://github.com/abTEM/abTEM/pull/449)).

**HRTEM and CTF**
- `set_aberrations('scherzer')` C10 sign and ordering ([#471](https://github.com/abTEM/abTEM/pull/471)); `apply_ctf` no longer writes the waves' energy into the CTF ([#489](https://github.com/abTEM/abTEM/pull/489)).

**Core-loss**
- Continuum normalisation ([#364](https://github.com/abTEM/abTEM/pull/364)), the (2l+1) double count ([#368](https://github.com/abTEM/abTEM/pull/368); L2,3 ÷3, M4,5 ÷5), site threshold and a spurious 1.02 factor ([#468](https://github.com/abTEM/abTEM/pull/468); K +3 to 4 %, L2,3 −22 to −27 %) and the vxc vacuum tail (−4 % at 3 eV). Single-channel frozen-phonon core loss was `num_configs` times too large or zero ([#387](https://github.com/abTEM/abTEM/pull/387)).

**Backscattering**
- Back-propagation is corrected ([#562](https://github.com/abTEM/abTEM/pull/562)) and ensembles work ([#499](https://github.com/abTEM/abTEM/pull/499)).

**Weighted distributions**
- Distribution weights are probabilities applied when the ensemble is reduced ([#466](https://github.com/abTEM/abTEM/pull/466)). In 1.0.10 a STEM focal spread was effectively a top-hat, an HRTEM Gaussian spread had a standard deviation of σ/√2, and tilt and aperture weights were ignored. The peak of the reduced intensity of a 200 kV, 25 mrad probe with `gaussian(σ, num_samples=11)` defocus is 1.76 times the 1.0.10 value at σ = 25 Å and 2.21 times at 50 Å. Frozen-phonon results are unchanged.
- New: `OrdinalAxis.weights`/`from_distribution` and `reduce_ensemble(axis=)`. `gaussian` weights sum to one; `normalize='intensity'` and `'amplitude'` are deprecated; `.sum()`/`.mean()` over a weighted axis warn; negative or wrong-length weights raise `ValueError`. Bloch rotation spreads and noise axes carry no weights, as before. Zarr files with a weighted axis cannot be read by 1.0.10.

**Distributed computations**
- The client's configuration reaches the workers of a `distributed` client, also for `to_tiff` and `to_zarr(compute=False)` ([#346](https://github.com/abTEM/abTEM/pull/346)). Workers used to see only the YAML defaults, so for example `precision='float64'` runs were computed in `float32`. Distributed results obtained with a non-default configuration are worth repeating.

**Other**
- FFTW `fftn` over three axes transformed the wrong axes and strided input with `overwrite_x=True` raised ([#558](https://github.com/abTEM/abTEM/pull/558)); a lazy `fft2_convolve` had the wrong shape for long kernels ([#577](https://github.com/abTEM/abTEM/pull/577)).
- `Waves.phase_shift` relabelled reciprocal-space waves and widened complex64 ([#550](https://github.com/abTEM/abTEM/pull/550)), as did `tile(renormalize=True)` ([#414](https://github.com/abTEM/abTEM/pull/414)); 1D `interpolate` lost float64/complex dtypes ([#427](https://github.com/abTEM/abTEM/pull/427)); `bandlimit` and `block_direct(radius=0)` kept the direct beam on some grids ([#506](https://github.com/abTEM/abTEM/pull/506)).
- `StructureFactorArray.get_projected_potential` honours `sampling=` and an integer `gpts` and `IndexedDiffractionPatterns.positions_dict` is complete ([#456](https://github.com/abTEM/abTEM/pull/456)).

### Fixed: errors and crashes

- No longer raising: `Images.scan_noise`, `apply_ctf` at a second energy, `number - Images`, lazy `gaussian_filter` with a constant boundary, lazy `normalize`, single-point `GridScan`, noisy near-orthogonal `Potential` cells, tilted eager Bloch exit waves with scalar thickness, `IndexedDiffractionPatterns.sort()`, core loss on 16 or 17 pixel grids, `AnnularDetector` over a `LineScan` with an extra ensemble axis, GPAW 26 calculators, frozen-phonon `GPAWPotential`, ensemble backscattering, A/B/C centring, graphene repeated along c, and numba typing on some numba/numpy pairings.
- `TransitionPotentialArray.filter_sites` with `Atoms` of several elements and a threshold no longer raises `IndexError`; it returns the kept atoms of the element of the transition potential, as `Atoms` for `Atoms` input and as positions for positions ([#375](https://github.com/abTEM/abTEM/pull/375)).
- `show(overlay=...)` of an ensemble that has no base axes, such as the integrated core-loss measurements of the core-loss tutorial, gave more line labels than lines, and an ensemble of complex lines fewer. Matplotlib 3.11 raises an error for this ("label must be scalar or have the same length as the input data"); older versions took the whole list as the label. The lines are now labelled by the axes that are overlaid.
- `excitations_weights` fails no longer on NumPy 2 (`np.math`). On CuPy 14.2 a lazy FFT in a dask worker thread no longer fails with `CUFFT_EXEC_FAILED` (see `cupy.fft-cache-size`).

### Changed: behaviour

- abTEM reads `~/.config/abtem` and `$ABTEM_CONFIG` as well as dask's configuration files ([#416](https://github.com/abTEM/abTEM/pull/416)); 1.0.10 ignored them. A leftover `cupy.fft-cache-size: 0 MB` there now disables the cuFFT plan cache.
- `cupy.fft-cache-size`, ignored in 1.0.10, is read and defaults to `auto` (25 % of the device memory per thread); `0 MB` disables the cache, `-1` removes the bound, and a plan larger than the bound runs uncached with a warning.
- `LineScan.angle` reports degrees ([#470](https://github.com/abTEM/abTEM/pull/470)). `SegmentedDetector(to_cpu=...)` defaults to `True` as documented ([#371](https://github.com/abTEM/abTEM/pull/371)). Exploded `show()` grids use 0.25 between panels ([#354](https://github.com/abTEM/abTEM/pull/354)).
- New errors instead of wrong results: backscattering with exit planes that do not start at the entrance plane or are not after every slice ([#562](https://github.com/abTEM/abTEM/pull/562), [#499](https://github.com/abTEM/abTEM/pull/499)); a built `TransitionPotentialArray` at another energy or grid ([#386](https://github.com/abTEM/abTEM/pull/386)); `PixelatedDetector(resample='uniform')` without reciprocal space ([#499](https://github.com/abTEM/abTEM/pull/499)); `transition_potential_scan` with `expansion_scope="full"` ([#506](https://github.com/abTEM/abTEM/pull/506)).
- Zarr arrays over 512 MiB use a multi-chunk layout and a failed write removes the partial file ([#363](https://github.com/abTEM/abTEM/pull/363), [#369](https://github.com/abTEM/abTEM/pull/369)). `GPAWParametrization` for Pm, Sm, Eu and Pu falls back to an unpolarised atom with a warning ([#467](https://github.com/abTEM/abTEM/pull/467)). Importing `abtem` no longer fails if `cupyx.scipy.ndimage` cannot be loaded ([#381](https://github.com/abTEM/abTEM/pull/381)).

## 1.0.10

Features:

- Expanded real-space multislice with propagator- and fully-corrected algorithms, and backscattered waves ([PR #236](https://github.com/abTEM/abTEM/pull/236))
    - Related internal function name change: standard multislice is now properly called `FourierMultislice`
- Updated `BullseyeAperture` to use smoothed aperture edges/corners ([PR #266](https://github.com/abTEM/abTEM/pull/266))
- Logarithmic scale display for `DiffractionPatterns` and images ([PR #303](https://github.com/abTEM/abTEM/pull/303))
- Finite-projection integrals 7x faster on CPU ([PR #309](https://github.com/abTEM/abTEM/pull/309))

Documentation:

- Expanded tutorial on real-space multislice
- Depth-profile visualization of potentials in the walkthrough
- Single-file Zarr zip storage, logarithmic display scaling, soft Bullseye apertures, anisotropic
  Debye-Waller factors and B-factor conversion helpers
- All published notebooks verified to run with this release

Dependencies:

- NumPy 2.0 or newer is now required ([PR #245](https://github.com/abTEM/abTEM/pull/245))
- GitHub actions based on `uv` and now cover more versions (including Python 3.14) ([PR #308](https://github.com/abTEM/abTEM/pull/308))
- New branching structure: `dev` for development, `main` for releases (only via PRs from `dev`)
- Support for Zarr 3 `ZipStore` (requiring `zarr>=3.1`)
    - Added Zstandard compression of the arrays in the ZipStore at default level 4 (hat tip: quantEM) ([PR #252](https://github.com/abTEM/abTEM/pull/252))
- Deprecated `[gpu]` optional dependency (as just specifying `cupy` will not install the correct CUDA version)
- Moved `testing`, `docs`, and `dev` from optional dependencies to groups
- Narrow Dask version exclusion to !=2025.12.*,!=2026.1.0,!=2026.1.1 ([PR #285](https://github.com/abTEM/abTEM/pull/285))
- Declared `sympy` as an optional dependency (`core-loss` extra), required for core-loss EELS form
  factors ([PR #320](https://github.com/abTEM/abTEM/pull/320))

Bugfixes:

- Frozen-phonon ensemble handling ([PR #267](https://github.com/abTEM/abTEM/pull/267) & [PR #292](https://github.com/abTEM/abTEM/pull/292))
  - May also have resulted in incorrect behavior with `ensemble_mean = False` for e.g. defocus distributions
- `CrystalPotential` with frozen phonons bugs (especially bad on – luckily rare – eager compute) ([PR #306](https://github.com/abTEM/abTEM/pull/306))
- Minor bugs, unsafe patterns, and dead code ([PR #265](https://github.com/abTEM/abTEM/pull/265))
- Anisotropic Debye-Waller factors for Bloch waves ([PR #271](https://github.com/abTEM/abTEM/pull/271))
  - Added helper functions to convert between crystallographic B-factors and thermal sigmas
- Added missing `.calculate_exit_waves` for `BlochwaveEnsemble` ([PR #294](https://github.com/abTEM/abTEM/pull/294))
- Silent atom drop when `z`-position lands in `SliceIndexedAtoms` blind spot ([PR #273](https://github.com/abTEM/abTEM/pull/273))
- Early-exit bug in `orthogonalize_cell` ([PR #291](https://github.com/abTEM/abTEM/pull/291))
- Fixed broken tutorial workflow for core-loss filtered imaging ([PR #284](https://github.com/abTEM/abTEM/pull/284))
  - Minor performance improvements for `transition_potential_scan` ([PR #286](https://github.com/abTEM/abTEM/pull/286))
- `Bullseye` aperture: `ring_width` and `spoke_width` are now validated, rejecting values that previously
  produced a silently wrong (solid disk) aperture; docstring corrected to describe the actual fractional
  units introduced by the soft-edge redesign ([PR #319](https://github.com/abTEM/abTEM/pull/319))
- Unified the task-level progress bar config key on `diagnostics.task_progress` (Bloch-wave code paths
  previously read a different, non-functional key) ([PR #321](https://github.com/abTEM/abTEM/pull/321))

## 1.0.9

Dependencies:

- Support for `scipy>=1.7` and `cupy>=12`.
- Restricted Dask versions (`>=2022.12.1,!=2025.12.*,!=2026.1.*`) to avoid an issue with Numba in the latest ones

## 1.0.8

Starting the changelog with version 1.0.8.

Features:

- Fully featured Bloch-wave simulations
- Simple real-space multislice algorithm
- Core-loss filtered imaging
- Structured illumination (custom apertures and phase plates)

Documentation:

- Updated and fixed example gallery
- Appendix on convergence
- Expanded tutorial on orthogonal periodic supercells

Bugfixes:

- Numerous small bugfixes and improvements
