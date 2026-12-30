# Changelog

All notable changes to `tracer` are documented in this file.

## [1.2.0] - 2026-12-30

### Added

- **Continuum and local transfer helpers (`radiation`, `transfer`):** Exposed `transfer::mean_transmission`, added single-transcendental `ContinuumSegment::from_emissivity` (with `optical_depth`, `transmission`, and `emitted` accessors), added `radiation::ContinuumEmissivity`, and added `transfer::diagonal_ali_step`.
- **Species and $\mathrm{H_2}$ spin helpers (`species`):** Added `Species::level_labels`, `Transition::einstein_b_ul`, `Species::einstein_b_lu`, `Species::has_any_partner`, `Species::select_excitation_method`, inverted collisional-row filtering ($E_{\mathrm{up}} < E_{\mathrm{low}}$) in `Species::from_lamda`, and Gerlich (1990) / Faure et al. (2013) $\mathrm{H_2}$ spin partitioning (`h2_spin_densities_gerlich`).
- **Grid-agnostic nonlocal ALI ray sweep (`transfer`):** Added `AngularDirection`, `spherical_quadrature`, `CharacteristicSegment`, `CharacteristicRay`, `cell_continuum_mean_intensity`, `active_nonlocal_transitions`, `ComovingVelocityGrid`, and `NonlocalMedium::sweep_cell`.

### Changed

- Pin `planetes-ext` to `v1.17.0` and `spectre` to `v2.1.0`.

## [1.1.4] - 2026-12-18

### Changed

- Pin `planetes-ext` to `v1.15.2` and `spectre` to `v2.0.1`.
- Added `cargo-deny` supply-chain configuration (`deny.toml`), a 28-day Cargo dependency cooldown (`.cargo/config.toml`), weekly scheduled audit workflow, `license = "MIT"`, and `publish = false`.

## [1.1.3] - 2026-12-12

### Changed

- Pin `spectre` to `v2.0.0`.

## [1.1.2] - 2026-12-11

### Changed

- Pin `spectre` to `v1.0.1` so `planetes-ext` resolves to a single version (`v1.15.1`).

## [1.1.1] - 2026-12-11

### Changed

- Update `planetes-ext` to `v1.15.1` and align dependency versions.

## [1.1.0] - 2026-12-11

### Added

- `Species::collision_rate_matrix_into` to fill an existing `(n_levels, n_levels)` collision rate matrix in place without allocating, hoisting temperature bracket lookups per partner and precomputing shifted Boltzmann weights once per level.
- `EscapeProbabilityWorkspace` (`new`, `optical_depths`, `solve_optically_thin`, `solve_warm`) for allocation-free warm-started local escape-probability equilibrium solves.

### Changed

- `piecewise_constant_step` evaluates a 4-term Taylor expansion for $|\tau| \le 10^{-4}$ (zero transcendentals) and at most one `exp`/`exp_m1` call elsewhere.

### Fixed

- Weighted Ng acceleration in `lambda_iteration` by $\max(|x_0|, 10^{-6})^{-2}$ with conditioning and $L_1$-norm safeguards plus an order-1 (Aitken) fallback for slow single-mode geometric decay.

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
