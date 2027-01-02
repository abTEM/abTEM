# Changelog

The changes of each release, newest first.

## Upcoming: 1.2.0

EBSD is new on `dev`. The phonon-loss workflow and the magnetic potentials and fields from GPAW below are already in the 1.1.0 package; their entries were held back from the 1.1.0 changelog until the open work on them lands.

Features:

- EBSD patterns by multislice reciprocity in the new `abtem.ebsd` package: `EBSD`, `EBSDReferencePattern`,
  `BackscatterDetector`, `EBSDPatternImages` and `ReferencePatternImages`, with a new `ebsd` extra (`h5py`,
  `spglib`) that `all` includes ([PR #612](https://github.com/abTEM/abTEM/pull/612))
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
- Magnetic potentials and fields from collinear GPAW calculations: `gpaw_magnetic_fields` builds the
  electrostatic potential, vector potential and magnetic field from the same calculator(s) in one call,
  returning a `GPAWMagneticFields` bundle with `.tile()`, `.combined_potential()` and `.show()`
  ([PR #326](https://github.com/abTEM/abTEM/pull/326))
- Behaviour change: the Fourier multislice and PRISM evaluate transmission functions on a grid 1.75 times finer
  than that of the waves and keep their frequencies inside the antialiasing aperture. Near a heavy nucleus the phase
  shift is several radians, and frequencies of the potential beyond the waves' grid change the scattering inside
  the aperture: with pixels of 0.05 Å the signal of a gold atom at 60-120 mrad and 200 kV is 2 % too high, where it
  was 21-23 %, and that of SrTiO3 changes by 4-6 %. The config key `potential.transmission-oversampling` sets the
  factor; 1 gives the results of the grid of the waves, which the real-space multislice still uses. A potential built
  with `build()` scatters as the unbuilt one: it holds its slices on both grids, so **a built potential takes four
  times the memory**. `Potential`, `GPAWPotential` and `ChargeDensityPotential` made with `coarse_grid=True` use the
  grid of the waves, built or not
  ([PR #761](https://github.com/abTEM/abTEM/pull/761))

Bugfixes:

- EBSD: the errors of a missing spglib or h5py carry the import error, and an EBSD reference pattern or an EMsoft
  master pattern made without an importable spglib warns or raises that spglib "could not be imported", with the
  cause, where it said spglib was not installed. An error of the symmetry search of an EBSD reference pattern other
  than spglib finding no symmetry reaches the caller; the pattern was built with the symmetry unknown
  ([PR #697](https://github.com/abTEM/abTEM/pull/697))
- Magnetic fields: `FieldArray.tile()` works for vector-valued fields, and unsupported `frozen_phonons`/`repetitions`
  on magnetic fields raise instead of being silently ignored ([PR #326](https://github.com/abTEM/abTEM/pull/326))
- The potentials with several ensemble axes that PRISM handles include an `EnergyResolvedAtomsEnsemble` (energy
  loss x configuration) ([PR #650](https://github.com/abTEM/abTEM/pull/650)), and a `GPAWPotential` of a single
  calculator with an `EnergyResolvedAtomsEnsemble` as `frozen_phonons` raises a `ValueError` at construction, as
  with an `AtomsEnsemble` ([PR #563](https://github.com/abTEM/abTEM/pull/563))
- Behaviour change: a `Potential` of an `EnergyResolvedAtomsEnsemble` with more than one snapshot (energies times
  configurations) is no longer sliced and gridded commensurately with its first snapshot, in the 1.1.0 package and
  on `dev` before this fix; it is sliced like an `AtomsEnsemble` of several configurations, in equal slices on the
  plain grid. The same count applies to an `AtomsEnsemble` given as a multi-axis array: shape `(1, 3)` was searched
  on its first frame and is now sliced uniformly. For `bulk("Si", cubic=True) * (1, 1, 2)` with `slice_thickness=2` and `gpts=64` that is 6 slices of
  1.81 Å where there were 9 uneven ones, so phonon-loss results change. A single snapshot is still searched. The
  slice boundaries may now lie on atomic planes, so with several z-displaced configurations use
  `projection="finite"` (see the `EnergyResolvedAtomsEnsemble` notes), or give `num_slices` or a sequence of slice
  thicknesses to choose the slicing explicitly ([PR #735](https://github.com/abTEM/abTEM/pull/735))
- The spline interpolation fix of `interpolate_line` also applies to `momentum_resolved_spectrum` with a
  `SpectralSlitDetector`, whose values change by 5e-6 to 4e-5 of the maximum for random data in the cases checked
  ([PR #680](https://github.com/abTEM/abTEM/pull/680))
- `SpectralSlitDetector` in `momentum_resolved_spectrum` integrates, and `interpolate_line` with a `width`
  (also `interpolate_line_at_position`) averages, exactly over the requested width, centred on the line: the
  perpendicular samples are a midpoint rule over the width, two per smallest pixel, where they spanned
  `n = 2 floor(w / 2p) + 1` pixels and the slit weighed `n^2 / (n - 1)` pixel rows. A uniform pattern now gives
  `w / p` rows for every width `w` of pixel size `p`. Absolute slit S(q, E) values drop by up to a factor 2.25
  for slits wider than 2 pixels (2.24 at 2.007 pixels, 1.17 at 5.352, 1.13 at 10.703, 1.03 at 21.407). Slits of
  1 to 2 pixels, which took one row, now take `w / p` rows, up to twice as many, and slits narrower than a pixel,
  which took one row, now take `w / p` rows, so their values drop to `w / p` of the old ones. Relative values
  within one detector change wherever the pattern varies across the slit, because the strip no longer reaches
  beyond the width. A slit of width 0 stays a line cut, weighted as a strip `min(sampling)` wide (one pixel row
  for square pixels), a negative slit width raises a `ValueError`, and so does a negative `width` in
  `interpolate_line` and `interpolate_line_at_position`, where it was a line cut

Performance:

- `ScanNoiseTransform` (`Images.scan_noise`) evaluates the raster-scan sinusoidal distortion as a blocked
  matrix product using the separability of fast- and slow-axis pixel times, instead of broadcasting a
  `(num_components, n_x, n_y)` array. For a 512 x 512 frame with 1000 components, peak allocation per axis
  drops from ~4 GB to ~26 MB; values agree to float64 rounding
  ([PR #731](https://github.com/abTEM/abTEM/pull/731))

Documentation:

- New tutorial on phonon-loss spectroscopy: energy-resolved frozen phonons, the decomposition into total, elastic
  and diffuse intensity, the momentum-resolved spectrum $S(q, E)$, the spectral detectors and detailed-balance
  thermal weighting

Planned for this release (not yet merged):

- Support for skewed pixels (non-orthogonal x,y,z cell axes) ([PR #282](https://github.com/abTEM/abTEM/pull/282))
- Plasmons: fast `PhaseScramblePlasmons` for multislice and PRISM, and `MonteCarloPlasmons` for Bloch waves
  ([PR #385](https://github.com/abTEM/abTEM/pull/385))

## Upcoming: 1.1.1

Bugfixes:

- The infinite projection, the default, places atoms at their exact positions
  ([#747](https://github.com/abTEM/abTEM/issues/747)). Each atom was shared between four pixels, so the
  high-angle signal depended on where it sat inside a pixel: a carbon atom between two or four 0.1 Å pixels
  was 9 % or 19 % low in a 50–90 mrad annular signal, and with frozen phonons of 0.08 Å rms the mean was 12 %
  low, however the gpts matched the equilibrium structure. Each atom is now spread over 10 × 10 pixels
  (18 × 18 in double precision) with a smooth kernel whose transform is divided out, so that up to the
  antialiasing cutoff a potential on a coarse grid holds the same frequencies as one on a fine grid, to the
  rounding of the precision. Beyond the cutoff the potential is tapered to zero at the Nyquist frequency,
  which keeps it from ringing around an atom between pixels. **Results change** for every infinite projection,
  also of `GaussianProjectionIntegrals`. For light elements high-angle signals rise to their converged values.
  **Heavy elements need a finer sampling than the default 0.05 Å for high-angle signals**: their
  phase shift is several radians near the nucleus, where the frequencies of the potential beyond the cutoff
  still change the wave, and the taper removes part of them. At 200 kV and 0.05 Å the 60–120 mrad signal of
  a gold atom is now 21 % to 23 % too high wherever it sits in a pixel (before: 3 % to 4 %), and of a
  strontium atom 6 % to 7 %; at 0.025 Å they are within 4 %. Check the convergence of the signal you
  measure. Simulations of large models take up to about 1.15 times as long as before on a
  GPU and 1.4 times on six CPU cores; building a potential with `GaussianProjectionIntegrals` takes up to
  1.7 times as long. With `antialias.cutoff` set above 2/3 the phase factors of the atoms are summed directly
  instead, at a cost that grows with the number of atoms
- The finite projection, `projection="finite"`, no longer depends on where an atom sits inside a pixel either
  ([#747](https://github.com/abTEM/abTEM/issues/747)). It interpolated the potential itself at the pixels,
  which aliased its sharp core: in the same test a carbon atom on 0.1 Å pixels was 17 % low on a pixel, 5 %
  between two and 11 % between four. Its radial tables now hold the potential band-limited to the grid.
  **Results change** as for the infinite projection, `GPAWPotential` and `ChargeDensityPotential` included,
  and heavy elements need a finer sampling here too. In both projections the potential near a nucleus is that
  of the grid's frequencies, not the analytic one: with 0.05 Å pixels it differs for gold by up to 17 % within
  0.1 Å of the nucleus, 8 % at 0.1–0.3 Å and 2 % at 0.3–0.5 Å (carbon: 13 %, 4 % and 0.8 %). The finite
  projection builds about as fast as before on a CPU and up to 8 times as fast on a GPU, where the integrals
  along z are now interpolated on the device. The table of an element takes longer to make (0.1–0.4 s instead
  of 0.04–0.1 s), and `GPAWPotential` makes one for each atom of the calculator, not for each element
- Two parameters of `QuadratureProjectionIntegrals` mean something else. The smallest radius of the table is the
  finest sampling divided by 25 times `inner_cutoff_factor` (before: by the factor itself), and
  `integration_step` holds beyond 1 Å from the atom only, with smaller steps nearer to it
- The `sigmas` of a parametrization, which smooth the potential of an element by a Gaussian, are applied exactly by
  the finite projection. It filtered the slices with a Gaussian sampled at the pixels, which is wrong for a width
  below about a pixel: with 0.05 Å on 0.1 Å pixels up to 10 % of a Fourier coefficient, with 0.03 Å 17 %.
  `GaussianProjectionIntegrals` ignored the `sigmas` of its `parametrization` and now applies them; `sigmas`
  given to its `gaussian_parametrization` alone raise a `ValueError`. The infinite projection was right
- `GaussianProjectionIntegrals` adds the core correction of an atom at z = 0 once. Where the slice thicknesses
  summed to just above the height of the cell, by rounding, the atom's periodic image added it to the last slice
  too, which changed the potential of a carbon atom by up to about 10 % at 5 1/Å
- A `Potential` of atoms with a NaN or infinite coordinate raises a `ValueError` that names the atom. The infinite
  projection gave a potential of NaN, and the finite one left the atom out
- The colour bar and axis label of a `PotentialArray` (what `Potential.build()` and the Bloch-wave
  `get_projected_potential` return) read "projected potential [V·Å]" where they said "potential [eV / e]". The
  slices hold the potential integrated along z, so their unit has the length; the values are unchanged. The radial
  line profiles of a parametrization are not projected: their unit is written V rather than eV / e, and so is the
  potential in the documentation of the `cutoff_tolerance` of the integrals
- `depth_profile` and `show_depth_profile` of a potential, a magnetic field or a vector potential integrate along
  the projected axis, where they summed the pixels without their size: the values doubled whenever the sampling
  halved, and the label (V·Å) did not fit them. The profile is now the sum times the sampling along the axis, so it
  no longer depends on the sampling, and its unit has one more Å (V·Å² for a potential, Å²T for a magnetic field,
  Å³T for a vector potential). The values change by that sampling [Å]; rescale a `vmin` or `vmax` passed to
  `show_depth_profile`
- `grid.round-to-fast-fft` takes `1` and `0` as `true` and `false`, so `ABTEM_GRID__ROUND_TO_FAST_FFT=1` works; it
  raised a `ValueError` at every `Potential` ([PR #734](https://github.com/abTEM/abTEM/pull/734))
- `potential.slice-chunk-size` set to a value that `int()` does not turn into a positive integer (`null`, `0`,
  `-1`, `.inf`, a typo) chooses the size as `"auto"` does, with a `UserWarning` naming the key and the value, and
  `"AUTO"` in any case means `"auto"`; the multislice failed with a raw `TypeError`, `ZeroDivisionError`,
  `AssertionError`, `OverflowError` or `ValueError` ([PR #734](https://github.com/abTEM/abTEM/pull/734))
- `dask.multi-gpu-devices` takes a single device index, so `ABTEM_DASK__MULTI_GPU_DEVICES=1` starts the cluster on
  GPU 1 and `0` on GPU 0; `1` raised a `TypeError` and `0` was ignored, spanning every GPU. `false` no longer spans
  every GPU either: it reaches dask-cuda's own error about `CUDA_VISIBLE_DEVICES`
  ([PR #734](https://github.com/abTEM/abTEM/pull/734))
- `max_batch` of a lazy `Potential.build()` (and of the builds of `CrystalPotential`, `ChargeDensityPotential`,
  `GPAWPotential`, `MagneticField` and `VectorPotential`) sets the size of a dask chunk along the slice axis; it
  had no effect, and the whole slice range was always one chunk. An integer gives at most that many slices per
  chunk, and `"auto"` as many as the memory budget or `potential.slice-chunk-size` allows for the members of one
  chunk. The default `None` keeps one chunk, as before. Each chunk repeats the setup of the potential for its
  members, so small chunks cost build time, and a lazy multislice joins the chunks of a lazily built potential into
  one array, as it does a single chunk, so chunking saves no memory there. A `max_batch` of any build (an eager one
  too), a `chunk_size` of any `generate_chunked_slices` and a `potential_chunk_size` of a multislice (that of a
  phase-scrambled crystal too, which does not read it) that is not a positive integer or `"auto"` raises a
  `ValueError` naming it at the call, not at the first slice or at `compute()`, where these failed with a `ZeroDivisionError`, `AssertionError` or `TypeError`, a bool was taken as 1, and a
  build ignored them; `max_batch` also accepts `None` ([PR #745](https://github.com/abTEM/abTEM/pull/745))
- `Potential`, `MagneticField` and `VectorPotential` no longer cut the plane on the entrance face of a periodic crystal ([#741](https://github.com/abTEM/abTEM/issues/741)). With the default commensurate slicing, a first atomic plane less than half a slice step below the face (every ASE `bulk(...)` crystal has one at z = 0) got a half slice, so it acted half a plane spacing from the next plane instead of a whole one, and under frozen phonons the atoms displaced out of the cell were wrapped into the empty slice at the exit and acted a whole cell too deep. On Si [001] this was +4.7 % / +1.3 % in a 47–84 mrad annular signal with the infinite projection (against 0.025 Å slicing of the atoms), and −32 % / −34 % with the finite projection (against 0.025 Å slicing of the atoms moved by `d / 2` or `d / 4`), at 2 Å / 1 Å slices; now −0.4 % / −0.3 % and +0.2 % / −0.3 %. The potential now translates its placed atoms along z, and wraps them, by the rule of `abtem.slicing.commensurate_slicing`: planes on a lattice go to the middle of a base step of the first lattice step (so the crystal keeps its termination), at least 0.5 Å from the faces where the lattice allows it, which fine slicing needs for frozen phonons (with two base steps per lattice step and `d` below 2 Å, e.g. Si at the default 1 Å, the most there is is `d / 4`, 0.34 Å); other planes are moved the least that puts the first half a slice and 0.5 Å from the face, or midway in a gap across the face that is narrower than that allows. `potential.z_shift` is the translation, and a new `z_shift` argument of `Potential`, `MagneticField` and `VectorPotential` sets it (`z_shift=0.0`, a given slicing, `num_slices` and `commensurate=False` give the slicing of 1.1, bit for bit). A box cut out of the crystal with `periodic=False` is not translated where that would move a plane out of it. The `slice_thickness` of a potential now goes with its `z_shift`: a potential of other atoms made with the same slices needs both, and a finite projection or frozen phonons given such thicknesses alone give a warning (also when the same thicknesses were written by hand; `z_shift=0.0` accepts them), as the slice limits then cut through the atomic planes (40–140 mrad signal of Si [001] 25 % too low at 2 Å slices with the finite projection). `GPAWPotential` and `ChargeDensityPotential` do not translate their atoms: for the same slices, make the `Potential` with `z_shift=0.0`. `potential.atoms`, the atoms given and `get_transformed_atoms()` keep the frame of 1.1 (untranslated); `get_transformed_atoms(translate=True)` and `to_atoms_ensemble()` are the atoms as sliced, translated. Explicit core-loss `sites` are given in the frame of `get_transformed_atoms()` (for a `CrystalPotential` its unit's atoms, tiled) and the simulation translates them by `z_shift`, so `sites=unit.get_transformed_atoms() * repetitions` is right as it was, also for a built potential, which keeps its `z_shift` through slicing, tiling and files; a configuration of `to_atoms_ensemble()` is in the translated frame and is not a valid explicit site list (use `sites=None`, which takes each configuration's own). **Results change** for crystals with a plane near a face, which is every `bulk(...)` crystal, and for a monolayer (moved to the middle of a slice): the exit wave differs from 1.1 by a free-space propagation of `z_shift`; against the depth the crystal was built at it acts `s / 2 − z_shift` early (`s` the base step), which is at most a base step where the nearest centre has the clearance (nothing for a plane on the face at slices of 1 Å and coarser), and up to 0.5 Å plus two base steps where it does not (a plane on the face of Si acts 0.45 Å late at 0.5 and 0.25 Å, one and two base steps). Compare with Bloch waves, or another code, of the crystal translated by `potential.z_shift`: with a plane on the face, the finite projection used to divide its potential between the entrance and the exit (the beam intensities of a 40 Å thick test crystal differ by 2 %). `num_slices` can drop by one (so `exit_planes` indices map to other depths), and thin-crystal HAADF changes more than the error above (+17 % for six cells of Si, mostly a correction: against the same slab in vacuum the old slicing was −10 %). `abtem.slicing.commensurate_slicing` returns the slices and the translation; `commensurate_slice_thickness` is unchanged.
- A frozen-phonon `CrystalPotential` no longer puts atoms on the faces of its unit together from pieces of
  different configurations. Such atoms, as in every `ase.build.bulk` crystal, were blurred, and the ADF signal of
  their columns was too high: for Si [001] 2.9 times at 60–120 mrad, for SrTiO3 2.7 times at 80–135 mrad, for Au
  1.5 times at 80–135 mrad, with displacements of 0.08 Å. Planes on the slice limits of the unit were also left out
  or doubled, 20–30 % more ADF signal. The configurations are now joined in the widest gap between the atoms along
  each axis, and the signal agrees with that of the same atoms in one `Potential`. A `UserWarning` is given when
  there is no such gap. Results of 1.0.10 to 1.1.0 with a mosaic of frozen phonons should be recalculated;
  `Potential(FrozenPhonons(atoms * repetitions, ...))` was right
- The automatic cropping window of C-PRISM (`SMatrix(upsample=True)`) is widened for the aberrations of the `ctf` of
  a scan or reduction. It held only the probe in focus and cut off a defocused or aberrated one: at 200 kV and
  22 mrad the ADF signal was 23 % too low at a defocus of −600 Å and 80 % at 1000 Å, where it is now within 0.1 %.
  Such scans take longer and more memory; a given `window_gpts` is used as before
- A CTF with a larger `semiangle_cutoff` than the S-matrix it reduces raises a `ValueError`. The S-matrix holds no
  plane waves beyond its own cutoff, so the results were those of the smaller aperture (for 25 mrad on a 20 mrad
  S-matrix, bright field 37 % too high and HAADF 10 % too low)
- `SMatrixArray.multislice` raises a `ValueError` for an S-matrix that was downsampled when it was built, as it is by
  default; the electrons scattered beyond the smaller grid were lost, 15 % of the signal at 40–70 mrad. Build it
  with `downsample=False` to propagate it through another potential
- `CTF`, `Aberrations`, `SpatialEnvelope` and `Probe` raise a `TypeError` for a keyword or aberration symbol they do
  not know, and `Probe` for aberrations as keywords next to an `Aberrations` object. They were ignored, so a
  misspelt `defocus`, or `Probe(focal_spread=80)`, gave the result without it
- The aberrations of a `Probe` can be assigned, as in `probe.defocus = 200`; this had no effect
- A detector whose `outer` angle is beyond the antialias cutoff of the simulation gives a `UserWarning`. The
  electrons scattered beyond the cutoff are lost, so the signal is too low: 71 % for copper at 70–170 mrad and a
  sampling of 0.1 Å. An outer angle beyond the grid already raised
- The core-loss transition potentials give a `UserWarning` in a cell smaller than their range, three times the decay
  length ħv/ΔE. The potentials of the periodic images of an atom are added to its own, and the signal is too strong:
  for Si L2,3 at 200 kV 7 to 9 times in one unit cell (5.4 Å), 2.5 times at 10.9 Å and 1.5 times at 16.3 Å; for
  losses above 450 eV less than 10 % at 10 Å. Repeat the cell laterally
- The automatic `centering` of `BlochWaves` and `StructureFactor` distinguishes atoms of different occupancy and
  thermal displacement. Superlattice reflections of a partly ordered alloy were dropped: for 77 Å of Pt3Co at
  200 kV the direct beam was 0.78 of the incident one instead of 0.44. `centering="P"` was right
- `to_zarr` raises a `FileExistsError` for an existing file or non-empty directory that is not a zarr store; it
  deleted everything in such a directory, although `overwrite` was not given. Replacing an existing zarr store
  without `overwrite=True` gives a `UserWarning`, and will raise in a later version. `to_zarr` and `from_zarr`
  take path objects
- A lazy `Probe` at one position, or other wave with one value along each ensemble axis, can be larger than
  `dask.chunk-size`: 4096 × 4096 points raised "Object cannot be automatically chunked"
- Bloch-wave diffraction patterns of several energies and several thicknesses can be plotted, and their members
  cropped and indexed; they raised an error
- `ChargeDensityPotential` and `GPAWPotential` work with the primitive cells of `ase.build.bulk` for fcc and diamond
  crystals, which raised an `OverflowError`
- `fft: mkl` works with mkl_fft 2.1 and later, where every transform raised a `TypeError`
- Double-channel core loss of a tilt series works with slices of different thickness; it raised a `ValueError`

## 1.1.0

A feature release on top of 1.0.12. It contains all fixes of 1.0.11 and 1.0.12. Several defaults change, so results computed with default arguments differ from 1.0.12: they are listed first.

### Changed: defaults and results

- Fourier multislice uses the exact free-space propagator by default, `FourierMultislice(order="exact")`; spatial frequencies beyond `k > 1 / λ` are evanescent, and tilted beams are propagated exactly. `order=1` is the paraxial propagator of earlier releases in multislice; PRISM has no `order` argument, and its results differ from 1.0.12 by a few 1e-4 relative. The propagator is exact for free-space propagation only; the coupling of the potential is the same approximation as before ([#298](https://github.com/abTEM/abTEM/pull/298), [#626](https://github.com/abTEM/abTEM/pull/626)).
- `FresnelPropagator` is renamed `FreeSpacePropagator`, since its default exact order is the angular spectrum method, not the Fresnel approximation ([discussion #683](https://github.com/abTEM/abTEM/discussions/683)); the private `_fresnel_propagator_array` and its tilted variants are renamed to match. The old names still work in this release, with a `FutureWarning`. A `FreeSpacePropagator` pickled with 1.1.0 does not unpickle with an earlier abTEM, as on a dask worker of an older version ([#725](https://github.com/abTEM/abTEM/pull/725)).
- Bloch waves default to the non-paraxial wave equation, `use_wave_eq="exact"`, the counterpart of the exact propagator ([#447](https://github.com/abTEM/abTEM/pull/447), [#448](https://github.com/abTEM/abTEM/pull/448)). For Si with `sg_max=0.5` the R factor to the 1.0.12 default stays below 1 % at 100–300 keV (at most 0.64 %), and is 0.3 to 1.8 % at 20 keV on the [001] zone axis with `g_max=2` (up to 4.4 % with `g_max=4`); it grows off the zone axis and with larger `g_max`. `use_wave_eq=False` is the textbook equation of earlier releases. Beams with λ|g⊥| ≥ 1 cannot propagate and are excluded with a warning.
- Bloch waves follow the `precision` setting, so they run in single precision by default and emit a `BlochWavePrecisionWarning`; set `precision="float64"` for the double-precision results of earlier releases. On the CPU, which solves the eigenproblem in double precision, single precision is accurate to about 2e-4 relative for beams down to 1e-3 of the strongest; on a GPU everything runs in single precision and the error grows with thickness, to a few 1e-3 at several thousand Å ([#449](https://github.com/abTEM/abTEM/pull/449)).
- `Potential` chooses its grid and slices commensurate with the atoms, so translation-equivalent atoms discretize identically ([#274](https://github.com/abTEM/abTEM/pull/274), [#347](https://github.com/abTEM/abTEM/pull/347)). `sampling` and `slice_thickness` are still the largest values accepted, also when given as numbers, but the grid is the coarsest commensurate one that meets the sampling (rounded up to a fast FFT size), and every atomic plane lies inside one slice, except a plane on a cell face, which the face cuts; some slices are empty. Existing scripts change: `Potential(si * (3, 3, 2), sampling=0.05, slice_thickness=1.0)` (cubic Si) has 336 × 336 grid points and 17 slices instead of 326 × 326 and 11, so a multislice runs up to twice as many slices. `commensurate=False` restores the plain grid; `gpts` and the new `num_slices` set the discretization explicitly. New config keys: `potential.sampling`, `potential.slice-thickness` and `grid.round-to-fast-fft`.
- `CrystalPotential` corrects the surfaces of a finite-projection unit by default (`correct_surfaces=True`; it was off in 1.0.12): the first and last slices equal those of a slab plus the potential the slab puts outside its entrance and exit planes, where the periodic stack held the potential of images of the unit beyond the surfaces. For Si at 100 kV, with 4 slices per unit and 0.1 Å sampling, the diffraction intensity is closer to the slab's by a factor 2.9 for atoms on the plane and 7 at 0.3 Å from it (5.6 and 14 with 8 slices per unit). Atoms of the unit within 0.3 Å of the entrance or exit plane give a warning (centre them with `atoms.center(axis=2)`); pass `correct_surfaces=False` for the previous slices. A crystal that stacks an unbuilt corrected `CrystalPotential` along z raises; a built one (a `PotentialArray` from `build()`) is a slab and must not be stacked along z ([#648](https://github.com/abTEM/abTEM/pull/648)).
- `OMP_NUM_THREADS` caps the threads of Numba's `parallel=True` kernels and of the interpolation pool of the finite-projection potential when `NUMBA_NUM_THREADS` is unset, where earlier releases used every usable CPU. `import abtem` then sets `NUMBA_NUM_THREADS` in the process environment, so child processes inherit the cap, and `numba.set_num_threads` above it raises. `NUMBA_NUM_THREADS` sizes the interpolation pool, and without either it has Numba's default, the number of usable CPUs, not `os.cpu_count()`. Potentials built with different thread counts differ in the last float32 bits ([#658](https://github.com/abTEM/abTEM/pull/658)).
- PRISM records the band limit of downsampled waves in the metadata key `antialias_sampling` (`adjusted_antialias_cutoff_gpts` in 1.0.12), and it survives `Waves.tile`. `AnnularDetector` with an automatic outer angle works at a numeric `downsample`, where 1.0.12 raised.
- `==` of objects with lazy content raises `LazyComparisonError` (a `TypeError`) where it guessed; lists, tuples and dicts of abTEM objects or numbers compare item by item, with the tolerance of `np.allclose` for numbers and exactly for integers ([#413](https://github.com/abTEM/abTEM/issues/413), [#715](https://github.com/abTEM/abTEM/pull/715)).
- `to_data_array()`, `to_hyperspy()` and `to_quantem()` of reciprocal-space `Waves` give fftshifted data on `kx`/`ky` axes in 1/Å, and those of `DiffractionPatterns(fftshift=False)` a shifted copy ([#572](https://github.com/abTEM/abTEM/pull/572)).
- `DiffractionPatterns.azimuthal_average` with step weighting bins in half-open rings, `c - width / 2 <= r < c + width / 2`: every pixel counts in exactly one bin, bin 0 is the direct beam alone, each bin averages about half as many pixels, and `width` is the full width of the ring (`width=1.5` gave 3). A 32 × 32 pattern at 0.1 Å sampling has 11 bins instead of 12, and bin averages of a radius ramp move by up to 0.29 of a pixel radius ([#564](https://github.com/abTEM/abTEM/pull/564)).
- `LineScan(sampling=...)` with `endpoint=True` spaces its positions at or below the requested sampling, as `GridScan` does: 10 Å at 0.3 Å gives 35 positions, not 34 positions 0.303 Å apart. A line of zero length given a sampling, and an axis of zero extent of a `GridScan` with `endpoint=False`, have one position and are simulated, where 1.0.12 raised a `ValueError`; the default scan sampling is the Nyquist sampling instead of 0.99 of it ([#564](https://github.com/abTEM/abTEM/pull/564)).
- Indexing a scan axis with a reversed slice (`dp[::-1]`) or a decreasing index array keeps the selected positions: the axis stays a scan axis with the first selected position as offset and a negative sampling, and reductions of a scan to images or line profiles return the positions in increasing order. An unevenly spaced index array on a scan axis (`im[[0, 1, 3]]`) gives a `NonLinearAxis` of the selected positions, where 1.0.12 kept a `ScanAxis` of the original sampling ([#696](https://github.com/abTEM/abTEM/pull/696)).
- `generate_slices`, `generate_chunked_slices` and `build` of every potential raise a `ValueError` for a slice range outside `0 <= first_slice <= last_slice <= len(potential)`; `CrystalPotential.generate_slices(first_slice=-1)` returned every slice and a `last_slice` past the end was clamped ([#659](https://github.com/abTEM/abTEM/pull/659)).
- `AnnularDetector` with `outer=None` integrates to `min(waves.cutoff_angles)` instead of its floor, the angle `show` draws; detected values move by up to 1.2e-3 relative (WSe2, 100 keV, `inner=50`) ([#499](https://github.com/abTEM/abTEM/pull/499)).
- `GPAWMagneticField` and `GPAWVectorPotential` rotate the field by default (`rotate_field="auto"`; `None` gives the unrotated field of 1.0.12), and `MagneticField` and `VectorPotential` interpolate their tables along z and choose their grid and slices as `Potential` does; the transverse components of the first slice near an atom move by up to 5 % of the field's maximum ([#326](https://github.com/abTEM/abTEM/pull/326)).
- `GPAWParametrization` values change with the Hankel step and the fit regularisation of [#329](https://github.com/abTEM/abTEM/pull/329): for Au the electron-scattering factor moves by −27 % at k = 0.06 1/Å and by −13 %, +11 % and −2.6 % at 0.12, 0.5 and 1.0 1/Å; for Si by under 0.5 %. A potential of a heavy element with this parametrization changes.
- Importing `abtem` with a section of configuration keys set to a value (for example `ABTEM_DIAGNOSTICS=1`) warns once; the keys of the section kept their defaults before ([#697](https://github.com/abTEM/abTEM/pull/697)).
- abTEM keys in dask configuration files (`~/.config/dask`, `$DASK_CONFIG`, `$DASK_ROOT_CONFIG`) are no longer read, and a `FutureWarning` at import names them; use a file in `~/.config/abtem` or `$ABTEM_CONFIG`, or the new `ABTEM_*` environment variables (`DASK_*` variables for abTEM keys still work, with a `FutureWarning`).
- Removed: `abtem.reconstruct` (ptychographic reconstruction, [#359](https://github.com/abTEM/abTEM/pull/359)), `abtem.mtf`, `abtem.mcf` (which could not be imported in 1.0.12) and the private `abtem.potentials._poisson`.

### Features

- `CrystalPotential(..., mixing="phase_scramble")` sums the frozen-phonon configurations of the unit in every slice with independent random phases, following B.G. Mendis, Microsc. Microanal. 29 (2023) 1111. Its diffuse intensity is not equal to that of frozen phonons and depends on the pool size and the slicing; `mixing="random"` (the default) is the choice for quantitative results. One set of phases mixes the whole slice, so a unit with more than one configuration must span the lateral cell: `repetitions[:2]` other than `(1, 1)` raise a `ValueError` ([#703](https://github.com/abTEM/abTEM/pull/703), [#723](https://github.com/abTEM/abTEM/pull/723)).
- Apple Metal: double precision (`device: mps` with `precision: float64`) in double-float arithmetic on the GPU, up to 16× faster than float64 on the CPU, with a `SlowFFTSizeWarning` where a grid is slow ([#620](https://github.com/abTEM/abTEM/pull/620)), and a double-precision band solver for Bloch waves on a Mac ([#700](https://github.com/abTEM/abTEM/pull/700), [#702](https://github.com/abTEM/abTEM/pull/702)).
- Energy ensembles: `PlaneWave`, `Probe`, `SMatrix`, `BlochWaves` and `CTF` accept a list of energies and the `EnergyAxis` propagates through indexing, angular sampling and spot indexing ([#257](https://github.com/abTEM/abTEM/pull/257)); `BlochWaves` rotation ensembles over energy and orientation ([#521](https://github.com/abTEM/abTEM/pull/521)); multi-energy Bloch waves with `select_energy` ([#456](https://github.com/abTEM/abTEM/pull/456)).
- C-PRISM: `SMatrix(upsample=True)` reduces every probe from the complete plane-wave expansion of the aperture ([#318](https://github.com/abTEM/abTEM/pull/318)). PRISM-EELS for core loss: `SMatrix.transition_potential_scan`, with single and double channel and BiP-PRISM beam partitioning ([#289](https://github.com/abTEM/abTEM/pull/289), [#338](https://github.com/abTEM/abTEM/pull/338)).
- Convergent-beam electron diffraction from Bloch waves, `BlochWaves.calculate_cbed_patterns` ([#254](https://github.com/abTEM/abTEM/pull/254)), and `BlochWaves.calculate_scattering_matrix(z, lazy=True)`.
- Lorentzian, Voigtian and pseudo-Voigtian source-size distributions and filters ([#270](https://github.com/abTEM/abTEM/pull/270)).
- Radially variable detector sensitivity: `AnnularDetector`, `FlexibleAnnularDetector` and `SegmentedDetector` take `sensitivity=`, a `RadialSensitivity` given as a callable of the scattering angle in mrad or as a measured `(angles, values)` curve, with weights in `[0, 1]` measured from the detector centre; `show()` draws the efficiency ([#283](https://github.com/abTEM/abTEM/pull/283)).
- Large potentials on GPU are built in chunks of contiguous slices with bounded VRAM (config key `potential.slice-chunk-size`), with opt-in multi-GPU builds ([#269](https://github.com/abTEM/abTEM/pull/269)).
- New walkthrough sections and tutorials for energy ensembles, commensurate slicing, the exact propagator and PRISM-EELS; the installation page documents the pip extras.

### Performance

- Multislice of an ensemble of atoms (such as a 3DED rotation series) no longer rebuilds the potential for every scan chunk and shares the projection integrator between members ([#340](https://github.com/abTEM/abTEM/pull/340), [#350](https://github.com/abTEM/abTEM/pull/350)); an eager `SMatrix.build` of a reseeding `CrystalPotential` builds each pool once ([#666](https://github.com/abTEM/abTEM/pull/666)).
- Bloch waves: the exit waves are summed as two matrix products ([#630](https://github.com/abTEM/abTEM/pull/630)), the structure matrix is gathered on the device ([#635](https://github.com/abTEM/abTEM/pull/635)), and a band solver (`bloch.solver: band`) is chosen automatically on a GPU where it is estimated to be faster, and on macOS from 500 beams for float64 matrices: a quartz rotation series of 1000 Å took 0.23 s a frame at 1299 beams instead of 0.69 s on an Apple M2 ([#642](https://github.com/abTEM/abTEM/pull/642), [#702](https://github.com/abTEM/abTEM/pull/702)).

### Fixed

- PRISM: C-PRISM with a window smaller than the downsampled grid, and with several detectors in one scan, gives every detector the value it has when scanned alone ([#664](https://github.com/abTEM/abTEM/issues/664), [#665](https://github.com/abTEM/abTEM/issues/665)); C-PRISM chooses its retained modes in double precision in single-precision runs; PRISM averages a `CTF` ensemble once and leaves the `CTF` it is given unchanged; PRISM handles potentials with several ensemble axes, such as energy and configuration ([#650](https://github.com/abTEM/abTEM/pull/650)).
- Bloch waves no longer fail on macOS for complex structure matrices of about 2900 beams or more, run with a `g_max` above half the structure factor's ([#635](https://github.com/abTEM/abTEM/pull/635)), and run on ROCm GPUs ([#714](https://github.com/abTEM/abTEM/pull/714)); the band solver solves single-precision matrices on the CPU in double precision.
- Metal: NumPy arrays work as operands of device arrays ([#691](https://github.com/abTEM/abTEM/pull/691)), lazy arrays can be indexed with lists and masks, and the truth value of an array follows NumPy.
- Core-loss scans of frozen-phonon potentials ionise each configuration at its own displaced atoms, with `Potential` and with `CrystalPotential` (they used configuration 0's atoms and the equilibrium positions) ([#584](https://github.com/abTEM/abTEM/pull/584), [#585](https://github.com/abTEM/abTEM/pull/585)).
- `plane="xz"`, `"yx"` and `"zy"` of every builder are rotations; they returned the mirror image, so chiral structures had the wrong handedness, and `MagneticField` and `VectorPotential` rotate the magnetic moments with the atoms ([#587](https://github.com/abTEM/abTEM/pull/587)).
- `StructureFactorArray` and `SMatrixArray` round trips through zarr and lists keep their dtypes. An `SMatrixArray` zarr file written by 1.1 cannot be read by earlier versions; files of earlier versions read with float64 wave vectors.

### Dependencies

- Minimum versions: `numpy>=2.1.2` (1.0.12: `>=2.0.0`, without 2.1.0 and 2.1.1). `matplotlib>=3.8.4` and `dask>=2025.1.0` are as in 1.0.12. `numba` is as in 1.0.12: `>=0.63.1` off macOS, and below 0.63 on Intel Macs, the last version with wheels there.
- The `core-loss` extra is replaced by `gpaw` (`hankel` and `sympy`), and a new `all` extra installs `extra` and `gpaw` together, without the GPU extras below ([#329](https://github.com/abTEM/abTEM/pull/329), [#269](https://github.com/abTEM/abTEM/pull/269)). New `cuda12` and `cuda13` extras install CuPy for NVIDIA GPUs together with the CUDA libraries as pip wheels, so only a recent NVIDIA driver is needed ([#717](https://github.com/abTEM/abTEM/pull/717)). New `mps` extra for the Metal backend (macOS on arm64, torch 2.14 or later).

### Known issues

- `RealSpaceMultislice(expansion_scope="full")` is not reliable yet. Its backscatter source is not linear in the incident wave, and unequal slice thicknesses add spurious reflections; the source is subtracted from the forward wave, so the transmitted wave is affected too, with or without `return_backscattered`. The backscattered waves (`return_backscattered=True`) are in addition back-propagated without their round-trip phase ([#685](https://github.com/abTEM/abTEM/pull/685), [#690](https://github.com/abTEM/abTEM/pull/690)). The fixes belong to a later release.
- `SMatrix` and `Probe` order the energy and frozen-phonon axes differently with `ensemble_mean=False`.
- A built `CrystalPotential` with corrected surfaces (a `PotentialArray` from `build()`) used as the unit of a crystal stacked along z is wrong at every junction between the repetitions, and is not refused; stack the unit itself (`CrystalPotential(unit, (1, 1, 4))`), or build the inner crystal with `correct_surfaces=False`.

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
