# Changelog

All notable changes to `tracer` are documented in this file.

## [1.0.0] - 2026-12-08

First stable release of `tracer`, providing molecular and atomic excitation, continuum and background radiation fields, Doppler line profiles and blending, formal radiative transfer, and spectral-image observables.

### Added

- **Prepared species and collisions (`species`):**
  - `Species::from_lamda` preparing LAMDA catalogues with zero-based level indices, selectable `FrequencyConvention::{EnergyGap, Tabulated}`, and validated radiative and collisional tables.
  - Multi-partner collisional rate matrices (`collision_rate_matrix`, `CollisionPartner`, `CollisionalTransition`) with linear temperature interpolation and detailed balance, plus thermal para/ortho-$\mathrm{H_2}$ partitioning (`h2_spin_densities`, `H2SpinDensities`).
  - Convenience methods on `Species` for LTE populations, collision matrices, radiative couplings, statistical equilibrium, escape-probability equilibrium, net radiative cooling, line-center coefficients, and homogeneous-slab observables.
- **Local and nonlocal statistical equilibrium (`excitation`):**
  - `lte_populations`, `statistical_equilibrium`, and `escape_probability_equilibrium` (`EscapeGeometry::{UniformSphere, ExpandingSphere, PlaneParallelSlab}`, `EscapeProbabilitySolution`) powered by subtraction-free blocked Grassmann–Taksar–Heyman (GTH) elimination.
  - Nonlocal statistical-equilibrium iteration (`lambda_iteration`, `NonLteSolution`) supporting ordinary Lambda iteration, diagonal accelerated Lambda iteration (`AliTransition`), and optional Ng acceleration (`IterationMethod::{LambdaIteration, DiagonalAli}`).
  - Automatic regime selectors (`ExcitationMethod::select`, `IterationMethod::select`) alongside explicit variant construction.
  - Per-molecule net radiative cooling rate (`net_radiative_cooling`) for optically thin, escape-probability, and converged nonlocal radiation fields.
- **Background and continuum radiation (`radiation`):**
  - Composite Galactic interstellar radiation field (`galactic_isrf`) and log-log natural cubic spline fields (`TabulatedRadiationField`).
  - Wavelength-interpolated dust continuum (`ContinuumCoefficients`, `ContinuumSample`) and reusable precomputed segment transmission/emission (`ContinuumSegment`).
- **Line profiles, blending, and moving-gas ray tracing (`line`):**
  - `DopplerWidth` (from $b$, FWHM, or thermal + microturbulent broadening), `LineCoefficients::from_populations`, and `LineCoefficients::from_hitran_lte` using `spectre::database::PartitionFunction`.
  - Analytic and tabulated `DopplerProfile` evaluation, profile- and angle-averaged scattering integrals (`scattering_integral`, `DirectionalIntensity`), channel-specific blend selection (`BlendWindow`), velocity-windowed and wide-band frequency-grid blending (`blended_coefficients`, `blended_coefficients_on_grid`), and precomputed continuum/velocity-bounds ray caching (`BlendedRay`).
  - Isolated, blended, mirrored, and direct foreground stellar-beam ray tracing (`trace_isolated_line`, `trace_blended_lines`, `trace_mirrored_blended_lines`, `transmit_stellar_spectrum`) plus velocity-gradient subdivision (`uniform_velocity_subdivision`, `resonance_subdivision`, `SubdivisionMethod::select`).
- **Formal radiative transfer and sweeps (`transfer`):**
  - Piecewise-constant, linear two-endpoint, and parabolic three-point formal transfer kernels (`piecewise_constant_step`, `linear_short_characteristic`, `parabolic_short_characteristic`, `FormalTransferMethod::select`, `EmissionLimit`), path-averaged intensity (`mean_segment_intensity`), and transmission (`transmitted_intensity`).
  - Linear and polynomial upwind interpolation (`UpwindInterpolation`, `PolynomialUpwindInterpolation`), multi-segment short-characteristic sweeps (`CharacteristicSweep`), and successive scattering-order accumulation (`successive_scattering_orders`).
- **Observables and channel maps (`observable`):**
  - Homogeneous-slab line diagnostics (`slab_line_observables`, `LineObservables`), uniform frequency passbands (`frequency_passband`), sub-channel velocity sampling (`sample_channel_velocity`), unresolved `flux_density`, and projected-area-weighted `ChannelMap` with signed-intensity support.
- **Error handling and dependencies:**
  - Per-module `#[non_exhaustive]` `thiserror` error enums (`SpeciesError`, `ExcitationError`, `RadiationError`, `LineError`, `TransferError`, `ObservableError`).
  - Built against `spectre` `v1.0.0` and `planetes-ext` `v1.14.0` (`features = ["ndarray"]`).
