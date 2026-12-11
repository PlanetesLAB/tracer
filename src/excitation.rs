//! Local and nonlocal statistical equilibrium, LTE populations, and escape probabilities.

use std::collections::VecDeque;
use std::error::Error;
use std::f64::consts::PI;
use std::num::NonZeroUsize;

use codata::aliases::{C_CGS, H_CGS};
use ndarray::Axis;
use ndarray::linalg::general_mat_mul;
use ndarray::s;
use planetes_ext::arrays::CompensatedSum;
use planetes_ext::types::{RMatrix, RVector};
use spectre::database::Level;
use thiserror::Error;

use crate::line::DopplerWidth;
use crate::line::absorption_cross_section;

/// Errors returned by statistical-equilibrium and nonlocal iteration solvers.
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum ExcitationError {
    #[error("collision matrix shape {shape:?} does not match {levels} levels")]
    InvalidLevelMatrix {
        levels: usize,
        shape: (usize, usize),
    },

    #[error("transition {upper} -> {lower} is out of range for {levels} levels")]
    TransitionOutOfRange {
        upper: usize,
        lower: usize,
        levels: usize,
    },

    #[error("expected {expected} level populations, got {actual}")]
    PopulationCountMismatch { expected: usize, actual: usize },

    #[error("expected {expected} line optical depths, got {actual}")]
    OpticalDepthCountMismatch { expected: usize, actual: usize },

    #[error("total transition rate matrix contains a negative or non-finite entry")]
    InvalidTransitionRate,

    #[error(
        "multiple closed communicating classes of levels; relative populations are undetermined"
    )]
    MultipleClosedClasses,

    #[error("equilibrium populations could not be resolved")]
    UnresolvedPopulations,

    #[error(
        "nonpositive or non-finite escape probability for transition {upper} -> {lower} at optical depth {optical_depth}"
    )]
    InvalidEscapeProbability {
        upper: usize,
        lower: usize,
        optical_depth: f64,
    },

    #[error("excitation iteration failed to converge in {iterations} updates")]
    DidNotConverge { iterations: usize },

    #[error(
        "cell count mismatch: {populations} population vectors, {collisions} collision matrices, {radiation} radiation lists"
    )]
    CellCountMismatch {
        populations: usize,
        collisions: usize,
        radiation: usize,
    },

    #[error("solving level populations in cell {cell}: {source}")]
    CellSolve {
        cell: usize,
        #[source]
        source: Box<Self>,
    },

    #[error("transport callback failed: {0}")]
    Transport(#[source] Box<dyn Error + Send + Sync>),
}

/// Fractional LTE populations, in input level order, at `temperature_k` ($\mathrm{K}$).
///
/// The energy zero is arbitrary and the partition sum runs over the supplied levels.
#[must_use]
pub fn lte_populations(levels: &[Level], temperature_k: f64) -> Vec<f64> {
    let ground = levels
        .iter()
        .map(|level| level.energy.as_wavenumber_cm_inv())
        .fold(f64::INFINITY, f64::min);
    let mut populations: Vec<_> = levels
        .iter()
        .map(|level| {
            let gap = level.energy.as_wavenumber_cm_inv() - ground;
            level.weight.ln() - gap * codata::SECOND_RADIATION_CONSTANT_CGS / temperature_k
        })
        .collect();
    let peak = populations
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    for log_weight in &mut populations {
        *log_weight = (*log_weight - peak).exp();
    }
    let sum: f64 = populations.iter().sum();
    for fraction in &mut populations {
        *fraction /= sum;
    }
    populations
}

/// Geometry assumed when estimating the local photon escape probability $\beta(\tau)$.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EscapeGeometry {
    /// Homogeneous static sphere (Osterbrock 1974, Appendix 2).
    UniformSphere,
    /// Large-velocity-gradient expanding sphere (de Jong, Boland & Dalgarno 1980).
    ExpandingSphere,
    /// Plane-parallel slab closure with effective depth $3\tau$ (de Jong et al. 1975).
    PlaneParallelSlab,
}

impl EscapeGeometry {
    /// Evaluates the escape probability $\beta(\tau)$ at dimensionless
    /// line-center optical depth $\tau$. For spheres, supply the depth across
    /// the diameter.
    ///
    /// The fits describe absorbing media. With signed depths they can return
    /// factors above unity, negative thick-limit values, or (for an expanding
    /// sphere at $\tau \le -14$) `NaN`. No clamping is applied.
    #[must_use]
    pub fn probability(self, optical_depth: f64) -> f64 {
        let radius_depth = optical_depth / 2.0;
        match self {
            Self::UniformSphere if radius_depth.abs() < 0.1 => {
                1.0 - 0.75 * radius_depth + radius_depth.powi(2) / 2.5 - radius_depth.powi(3) / 6.0
                    + radius_depth.powi(4) / 17.5
            }
            Self::UniformSphere if radius_depth.abs() > 50.0 => 0.75 / radius_depth,
            Self::UniformSphere => {
                let correction = 0.5 / radius_depth.powi(2);
                0.75 / radius_depth
                    * (1.0 - correction
                        + (radius_depth.recip() + correction) * (-optical_depth).exp())
            }
            Self::ExpandingSphere if radius_depth.abs() < 0.01 => 1.0,
            Self::ExpandingSphere if radius_depth.abs() < 7.0 => {
                // One-sided de Jong, Boland & Dalgarno (1980) approximation doubled for unit thin limit.
                let scaled = 2.34 * radius_depth;
                -(-scaled).exp_m1() / scaled
            }
            Self::ExpandingSphere => 0.5 / (radius_depth * (radius_depth / PI.sqrt()).ln().sqrt()),
            Self::PlaneParallelSlab => {
                let scaled = 3.0 * optical_depth;
                if scaled.abs() < 0.1 {
                    1.0 - 1.5 * (optical_depth + optical_depth.powi(2))
                } else if scaled.abs() > 50.0 {
                    scaled.recip()
                } else {
                    -(-scaled).exp_m1() / scaled
                }
            }
        }
    }
}

/// Radiative coupling of one transition to a prescribed photon occupation number.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RadiativeCoupling {
    pub upper: usize,
    pub lower: usize,
    /// Spontaneous emission rate $A_{ul}$ in $\mathrm{s^{-1}}$.
    pub einstein_a: f64,
    /// Dimensionless photon occupation $\bar{n} = c^2 J_\nu/(2h\nu^3)$.
    /// Set to zero for spontaneous emission into vacuum.
    pub photon_occupation: f64,
}

/// Diagonal approximate-Lambda-operator (ALI) radiative coupling for one
/// isolated transition.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AliTransition {
    pub upper: usize,
    pub lower: usize,
    /// Spontaneous emission rate $A_{ul}$ in $\mathrm{s^{-1}}$.
    pub einstein_a: f64,
    /// Complement of the local diagonal Lambda operator, $1-\Lambda^*$.
    pub escape_fraction: f64,
    /// Effective nonlocal photon occupation after subtracting the local
    /// diagonal contribution of the previous population field.
    pub effective_occupation: f64,
}

/// Excitation model selected for a local medium.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExcitationMethod {
    /// Local thermodynamic equilibrium populations.
    Lte,
    /// Optically thin statistical equilibrium with prescribed radiation.
    OpticallyThin,
    /// Escape-probability statistical equilibrium with local line trapping.
    EscapeProbability,
}

impl ExcitationMethod {
    /// Recommends a local excitation method from the collision-to-radiative
    /// ratio $C_{ul}/A_{ul}$ and estimated line-center optical depth $\tau$.
    ///
    /// Selects [`Self::Lte`] when $(C_{ul}/A_{ul})\max(1,\tau)\ge100$,
    /// [`Self::OpticallyThin`] when $\tau\le0.01$, and
    /// [`Self::EscapeProbability`] otherwise. Callers may construct any variant
    /// explicitly.
    #[must_use]
    pub fn select(collision_to_radiative: f64, optical_depth: f64) -> Self {
        let tau = optical_depth.abs();
        if collision_to_radiative * tau.max(1.0) >= 100.0 {
            Self::Lte
        } else if tau <= 0.01 {
            Self::OpticallyThin
        } else {
            Self::EscapeProbability
        }
    }
}

/// Nonlocal statistical-equilibrium iteration scheme.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IterationMethod {
    /// Ordinary Lambda iteration with optional Ng acceleration interval.
    LambdaIteration { ng_interval: Option<NonZeroUsize> },
    /// Diagonal accelerated Lambda iteration with optional Ng acceleration interval.
    DiagonalAli { ng_interval: Option<NonZeroUsize> },
}

impl IterationMethod {
    /// Recommends an iteration scheme from the total line optical depth $\tau$
    /// and photon destruction probability $\epsilon=C_{ul}/(A_{ul}+C_{ul})$.
    ///
    /// Selects [`Self::LambdaIteration`] with 4-step Ng acceleration for
    /// $\tau<1$, [`Self::DiagonalAli`] with 8-step Ng acceleration for
    /// moderate-to-high optical depth, and monotonic [`Self::DiagonalAli`]
    /// without Ng in the extreme scattering regime ($\tau\ge500$ and
    /// $\epsilon\le10^{-3}$). Callers may construct any variant explicitly.
    #[must_use]
    pub fn select(optical_depth: f64, thermalization: f64) -> Self {
        let tau = optical_depth.abs();
        if tau < 1.0 {
            Self::LambdaIteration {
                ng_interval: NonZeroUsize::new(4),
            }
        } else if tau >= 500.0 && thermalization <= 1e-3 {
            Self::DiagonalAli { ng_interval: None }
        } else {
            Self::DiagonalAli {
                ng_interval: NonZeroUsize::new(8),
            }
        }
    }

    /// Returns the configured Ng acceleration interval, if enabled.
    #[must_use]
    pub const fn ng_interval(self) -> Option<NonZeroUsize> {
        match self {
            Self::LambdaIteration { ng_interval } | Self::DiagonalAli { ng_interval } => {
                ng_interval
            }
        }
    }
}

/// Reusable scratch storage for repeated local escape-probability equilibrium solves.
#[derive(Clone, Debug, Default)]
pub struct EscapeProbabilityWorkspace {
    eq: EquilibriumWorkspace,
    scales: Vec<(f64, f64, f64)>,
    optical_depths: RVector,
    effective: Vec<RadiativeCoupling>,
    candidate: RVector,
}

impl EscapeProbabilityWorkspace {
    /// Allocates buffers sized for `levels` energy levels and `transitions` radiative lines.
    #[must_use]
    pub fn new(levels: usize, transitions: usize) -> Self {
        Self {
            eq: EquilibriumWorkspace::new(levels),
            scales: Vec::with_capacity(transitions),
            optical_depths: RVector::zeros(transitions),
            effective: Vec::with_capacity(transitions),
            candidate: RVector::zeros(levels),
        }
    }

    /// Line-center optical depths from the most recent [`Self::solve_warm`] call.
    #[must_use]
    pub fn optical_depths(&self) -> &[f64] {
        self.optical_depths.as_slice().unwrap_or(&[])
    }

    /// Solves optically thin statistical equilibrium in place without allocating.
    ///
    /// # Errors
    /// Propagates [`ExcitationError`] from the linear population solve.
    pub fn solve_optically_thin(
        &mut self,
        levels: &[Level],
        collisions: &RMatrix,
        lines: &[RadiativeCoupling],
        populations: &mut RVector,
    ) -> Result<(), ExcitationError> {
        let n = levels.len();
        if populations.len() != n {
            *populations = RVector::zeros(n);
        }
        solve_with_rates(
            levels,
            collisions,
            lines.iter().copied().map(Into::into),
            populations,
            &mut self.eq,
        )
    }

    /// Solves local escape-probability equilibrium in place, warm-starting from
    /// `populations` when it already holds a valid normalized distribution.
    ///
    /// Uses undamped fixed-point updates for the first 5 iterations (enabling
    /// single-solve convergence on smooth time-integration steps), then
    /// transitions to damped updates to suppress thick-line oscillations.
    /// Returns the number of linear solves performed.
    ///
    /// # Errors
    /// Returns [`ExcitationError`] for invalid inputs, nonpositive escape
    /// probabilities, or failure to converge within 9999 iterations.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_warm(
        &mut self,
        levels: &[Level],
        collisions: &RMatrix,
        lines: &[RadiativeCoupling],
        column: f64,
        width: DopplerWidth,
        geometry: EscapeGeometry,
        populations: &mut RVector,
    ) -> Result<usize, ExcitationError> {
        const POP_TOL: f64 = 1e-6;
        const POP_FLOOR: f64 = 1e-8;
        const UNDAMPED_ITERS: usize = 5;

        let n = levels.len();
        let n_lines = lines.len();
        let has_warm_start = populations.len() == n
            && populations.iter().all(|v| v.is_finite() && *v >= 0.0)
            && populations.sum() > 0.0;
        if !has_warm_start {
            if populations.len() != n {
                *populations = RVector::zeros(n);
            }
            solve_with_rates(
                levels,
                collisions,
                lines.iter().copied().map(Into::into),
                populations,
                &mut self.eq,
            )?;
        }

        self.scales.clear();
        self.scales.reserve(n_lines);
        for line in lines {
            if line.upper >= n || line.lower >= n {
                return Err(ExcitationError::TransitionOutOfRange {
                    upper: line.upper,
                    lower: line.lower,
                    levels: n,
                });
            }
            let upper = &levels[line.upper];
            let lower = &levels[line.lower];
            let gap = upper.energy.as_wavenumber_cm_inv() - lower.energy.as_wavenumber_cm_inv();
            let opacity = column * absorption_cross_section(gap.recip(), line.einstein_a, width);
            let ratio = upper.weight / lower.weight;
            let energy_k = gap * codata::SECOND_RADIATION_CONSTANT_CGS;
            self.scales.push((opacity, ratio, energy_k));
        }

        if self.optical_depths.len() != n_lines {
            self.optical_depths = RVector::zeros(n_lines);
        }
        update_optical_depths(lines, &self.scales, populations, &mut self.optical_depths);

        self.effective.clear();
        self.effective.extend_from_slice(lines);
        if self.candidate.len() != n {
            self.candidate = RVector::zeros(n);
        }

        for iteration in 1..=9999 {
            for ((line, adjusted), &tau) in lines
                .iter()
                .zip(&mut self.effective)
                .zip(&self.optical_depths)
            {
                let escape = geometry.probability(tau);
                if !escape.is_finite() || escape <= 0.0 {
                    return Err(ExcitationError::InvalidEscapeProbability {
                        upper: line.upper,
                        lower: line.lower,
                        optical_depth: tau,
                    });
                }
                adjusted.einstein_a = line.einstein_a * escape;
            }
            solve_with_rates(
                levels,
                collisions,
                self.effective.iter().copied().map(Into::into),
                &mut self.candidate,
                &mut self.eq,
            )?;
            let populations_stable = populations
                .iter()
                .zip(&self.candidate)
                .all(|(&old, &new)| (old - new).abs() <= POP_TOL * old.max(new).max(POP_FLOOR));
            if populations_stable {
                populations.assign(&self.candidate);
                update_optical_depths(lines, &self.scales, populations, &mut self.optical_depths);
                return Ok(iteration);
            }
            if iteration <= UNDAMPED_ITERS {
                populations.assign(&self.candidate);
            } else if iteration <= 10 {
                populations
                    .zip_mut_with(&self.candidate, |old, &new| *old = f64::midpoint(*old, new));
            } else {
                populations
                    .zip_mut_with(&self.candidate, |old, &new| *old = 0.7 * *old + 0.3 * new);
            }
            update_optical_depths(lines, &self.scales, populations, &mut self.optical_depths);
        }
        Err(ExcitationError::DidNotConverge { iterations: 9999 })
    }
}

/// Converged fractional populations and line-center optical depths from
/// [`escape_probability_equilibrium`], in input order.
#[derive(Clone, Debug, PartialEq)]
pub struct EscapeProbabilitySolution {
    pub populations: RVector,
    pub optical_depths: RVector,
    /// Number of feedback solves after the initial optically thin solve.
    pub iterations: usize,
}

/// Converged fractional populations from [`lambda_iteration`].
#[derive(Clone, Debug, PartialEq)]
pub struct NonLteSolution {
    /// Fractional populations in input cell and level order.
    pub populations: Vec<RVector>,
    /// Number of complete transport and population updates.
    pub iterations: usize,
}

/// Solves for normalized level populations at fixed collisional and radiative
/// rates.
///
/// Supply the collision matrix in $\mathrm{s^{-1}}$, indexed by
/// `[initial_level, final_level]` with zero diagonal. Returned fractions follow
/// input level order.
///
/// # Errors
/// Returns [`ExcitationError`] for an empty level list, mismatched collision
/// matrix shape, out-of-range transition indices, invalid total rates,
/// multiple closed level classes, or unresolved populations.
pub fn statistical_equilibrium(
    levels: &[Level],
    collisions: &RMatrix,
    lines: &[RadiativeCoupling],
) -> Result<RVector, ExcitationError> {
    let mut workspace = EquilibriumWorkspace::new(levels.len());
    let mut population = RVector::zeros(levels.len());
    solve_with_rates(
        levels,
        collisions,
        lines.iter().copied().map(Into::into),
        &mut population,
        &mut workspace,
    )?;
    Ok(population)
}

/// Solves local statistical equilibrium with escape-probability line trapping
/// in a homogeneous medium.
///
/// Supply the total species column density in $\mathrm{cm^{-2}}$ and a common
/// Gaussian Doppler width. For a sphere, the column spans its diameter. Each
/// transition uses the wavelength implied by its level-energy gap.
///
/// The iteration retains 70% of the previous population and averages successive
/// excitation temperatures. Convergence requires a population fixed point and a
/// mean relative excitation-temperature change below $10^{-6}$ for absorbing
/// lines with $\tau>0.01$. At a singular excitation temperature the population
/// test still applies.
///
/// # Errors
/// Returns [`ExcitationError`] for invalid equilibrium inputs, a nonpositive or
/// non-finite escape factor, or failure to converge in 9999 updates.
pub fn escape_probability_equilibrium(
    levels: &[Level],
    collisions: &RMatrix,
    lines: &[RadiativeCoupling],
    column: f64,
    width: DopplerWidth,
    geometry: EscapeGeometry,
) -> Result<EscapeProbabilitySolution, ExcitationError> {
    let n = levels.len();
    let mut workspace = EquilibriumWorkspace::new(n);
    let mut populations = RVector::zeros(n);
    solve_with_rates(
        levels,
        collisions,
        lines.iter().copied().map(Into::into),
        &mut populations,
        &mut workspace,
    )?;

    let mut scales = Vec::with_capacity(lines.len());
    let mut temperatures = Vec::with_capacity(lines.len());
    for line in lines {
        let upper = &levels[line.upper];
        let lower = &levels[line.lower];
        let gap = upper.energy.as_wavenumber_cm_inv() - lower.energy.as_wavenumber_cm_inv();
        // Opacity per unit population difference, integrated over the column.
        let opacity = column * absorption_cross_section(gap.recip(), line.einstein_a, width);
        let ratio = upper.weight / lower.weight;
        let energy_k = gap * codata::SECOND_RADIATION_CONSTANT_CGS;
        scales.push((opacity, ratio, energy_k));
        temperatures.push(excitation_temperature(line, &populations, ratio, energy_k));
    }

    let mut optical_depths = RVector::zeros(lines.len());
    update_optical_depths(lines, &scales, &populations, &mut optical_depths);
    let mut effective = lines.to_vec();
    let mut candidate = RVector::zeros(n);

    for iteration in 1..=9999 {
        for ((line, adjusted), &tau) in lines.iter().zip(&mut effective).zip(&optical_depths) {
            let escape = geometry.probability(tau);
            if !escape.is_finite() || escape <= 0.0 {
                return Err(ExcitationError::InvalidEscapeProbability {
                    upper: line.upper,
                    lower: line.lower,
                    optical_depth: tau,
                });
            }
            adjusted.einstein_a = line.einstein_a * escape;
        }
        solve_with_rates(
            levels,
            collisions,
            effective.iter().copied().map(Into::into),
            &mut candidate,
            &mut workspace,
        )?;
        let populations_stable = populations
            .iter()
            .zip(&candidate)
            .all(|(&old, &new)| (old - new).abs() <= 1e-6 * old.max(new).max(1e-20));
        let mut thick_count = 0_u32;
        let mut temperature_change = 0.0;
        for (i, line) in lines.iter().enumerate() {
            let (_, ratio, energy_k) = scales[i];
            let new = excitation_temperature(line, &candidate, ratio, energy_k);
            if let (Some(old), Some(current)) = (temperatures[i], new) {
                if optical_depths[i] > 0.01 {
                    thick_count += 1;
                    temperature_change += ((current - old) / current).abs();
                }
                temperatures[i] = Some(0.5 * old + 0.5 * current);
            } else {
                temperatures[i] = new;
            }
        }
        populations.zip_mut_with(&candidate, |old, &new| *old = 0.7 * *old + 0.3 * new);
        update_optical_depths(lines, &scales, &populations, &mut optical_depths);
        if iteration >= 10
            && populations_stable
            && (thick_count == 0 || temperature_change < 1e-6 * f64::from(thick_count))
        {
            return Ok(EscapeProbabilitySolution {
                populations,
                optical_depths,
                iterations: iteration,
            });
        }
    }
    Err(ExcitationError::DidNotConverge { iterations: 9999 })
}

/// Net radiative cooling rate per molecule in $\mathrm{erg\,s^{-1}}$ for
/// normalized `populations` and radiative transitions `lines`.
///
/// Sums $\Delta E_{ul} A_{ul} \beta(\tau_{ul}) [x_u - \bar{n}_{ul}((g_u/g_l) x_l - x_u)]$
/// using each transition's level-energy gap
/// $\Delta E_{ul} = h c (\tilde{\nu}_u - \tilde{\nu}_l)$. Supply
/// `trapping = Some((optical_depths, geometry))` for escape-probability
/// equilibrium, or `None` for optically thin or converged nonlocal radiation
/// fields ($\beta = 1$). Positive values indicate net radiative cooling of the
/// gas; negative values indicate net radiative heating by the background field.
/// Multiply by the local species number density ($\mathrm{cm^{-3}}$) to obtain
/// the volumetric cooling rate ($\mathrm{erg\,s^{-1}\,cm^{-3}}$).
///
/// # Errors
/// Returns [`ExcitationError`] if `populations` or `optical_depths` have the
/// wrong length, if a transition index is out of range, or if an escape factor
/// is nonpositive or non-finite.
pub fn net_radiative_cooling(
    levels: &[Level],
    lines: &[RadiativeCoupling],
    populations: &[f64],
    trapping: Option<(&[f64], EscapeGeometry)>,
) -> Result<f64, ExcitationError> {
    if populations.len() != levels.len() {
        return Err(ExcitationError::PopulationCountMismatch {
            expected: levels.len(),
            actual: populations.len(),
        });
    }
    if let Some((optical_depths, _)) = trapping
        && optical_depths.len() != lines.len()
    {
        return Err(ExcitationError::OpticalDepthCountMismatch {
            expected: lines.len(),
            actual: optical_depths.len(),
        });
    }

    let mut cooling = CompensatedSum::default();
    for (index, line) in lines.iter().enumerate() {
        if line.upper >= levels.len() || line.lower >= levels.len() {
            return Err(ExcitationError::TransitionOutOfRange {
                upper: line.upper,
                lower: line.lower,
                levels: levels.len(),
            });
        }
        let escape = match trapping {
            Some((optical_depths, geometry)) => {
                let tau = optical_depths[index];
                let beta = geometry.probability(tau);
                if !beta.is_finite() || beta <= 0.0 {
                    return Err(ExcitationError::InvalidEscapeProbability {
                        upper: line.upper,
                        lower: line.lower,
                        optical_depth: tau,
                    });
                }
                beta
            }
            None => 1.0,
        };
        let upper = &levels[line.upper];
        let lower = &levels[line.lower];
        let energy_erg = H_CGS
            * C_CGS
            * (upper.energy.as_wavenumber_cm_inv() - lower.energy.as_wavenumber_cm_inv());
        let x_u = populations[line.upper];
        let x_l = populations[line.lower];
        let net_rate = line.einstein_a
            * escape
            * (x_u - line.photon_occupation * ((upper.weight / lower.weight) * x_l - x_u));
        cooling.add(energy_erg * net_rate);
    }
    Ok(cooling.total())
}

fn update_optical_depths(
    lines: &[RadiativeCoupling],
    scales: &[(f64, f64, f64)],
    populations: &RVector,
    optical_depths: &mut RVector,
) {
    for ((depth, line), &(opacity, ratio, _)) in optical_depths.iter_mut().zip(lines).zip(scales) {
        *depth = opacity * (ratio * populations[line.lower] - populations[line.upper]);
    }
}

fn excitation_temperature(
    line: &RadiativeCoupling,
    populations: &RVector,
    weight_ratio: f64,
    energy_k: f64,
) -> Option<f64> {
    let upper = populations[line.upper];
    let lower = populations[line.lower];
    if upper <= 0.0 || lower <= 0.0 {
        return None;
    }
    let ratio = weight_ratio * lower / upper;
    let temperature = energy_k / ratio.ln();
    temperature.is_finite().then_some(temperature)
}

/// Solves nonlocal statistical equilibrium by Lambda iteration or diagonal ALI.
///
/// Supply one collision matrix and one vector of initial population fractions
/// per cell, using the shared level order. The transport callback receives the
/// previous population field and returns transitions in the same cell order.
///
/// Return [`RadiativeCoupling`] for ordinary Lambda iteration or
/// [`AliTransition`] for diagonal accelerated Lambda iteration with isolated
/// lines. Evaluate the diagonal operator at the previous opacity.
///
/// After each transport pass, all cells are updated at fixed radiation rates.
/// Convergence requires the largest absolute change in population fraction to
/// be at most `tolerance`.
///
/// # Ng acceleration
///
/// Ng extrapolates the populations toward their fixed point using four
/// consecutive solves with relative weights $w = \max(|x_0|, 10^{-6})^{-2}$,
/// falling back to order-1 (Aitken) extrapolation when the two-mode normal
/// matrix is ill-conditioned. Set `ng_interval` to `Some(n)` to attempt
/// extrapolation at multiples of `n` completed updates when four solved fields
/// are available, or `None` to disable it. See
/// [Ng (1974)](https://scixplorer.org/abs/1974JChPh..61.2680N) and
/// [Olson et al. (1986), Section 5](https://scixplorer.org/abs/1986JQSRT..35..431O).
///
/// # Errors
/// Returns [`ExcitationError`] when cell counts disagree, the transport
/// callback fails, a cell solve fails, or `max_iterations` is reached.
pub fn lambda_iteration<T: Into<RadiativeRates>>(
    levels: &[Level],
    collisions: &[RMatrix],
    mut populations: Vec<RVector>,
    mut transport: impl FnMut(&[RVector]) -> Result<Vec<Vec<T>>, Box<dyn Error + Send + Sync>>,
    tolerance: f64,
    max_iterations: usize,
    ng_interval: Option<NonZeroUsize>,
) -> Result<NonLteSolution, ExcitationError> {
    let mut history: VecDeque<Vec<RVector>> = VecDeque::new();
    let mut workspace = EquilibriumWorkspace::new(levels.len());
    for iterations in 1..=max_iterations {
        let radiation = transport(&populations).map_err(ExcitationError::Transport)?;
        if radiation.len() != populations.len() || collisions.len() != populations.len() {
            return Err(ExcitationError::CellCountMismatch {
                populations: populations.len(),
                collisions: collisions.len(),
                radiation: radiation.len(),
            });
        }
        let mut next = Vec::with_capacity(populations.len());
        for (cell, (rates, lines)) in collisions.iter().zip(radiation).enumerate() {
            let mut cell_pop = RVector::zeros(levels.len());
            solve_with_rates(
                levels,
                rates,
                lines.into_iter().map(Into::into),
                &mut cell_pop,
                &mut workspace,
            )
            .map_err(|source| ExcitationError::CellSolve {
                cell,
                source: Box::new(source),
            })?;
            next.push(cell_pop);
        }
        let converged = populations.iter().zip(&next).all(|(old, new)| {
            old.len() == new.len()
                && old
                    .iter()
                    .zip(new)
                    .all(|(old, new)| (new - old).abs() <= tolerance)
        });
        if converged {
            return Ok(NonLteSolution {
                populations: next,
                iterations,
            });
        }
        if let Some(interval) = ng_interval {
            if history.len() == 3 {
                if iterations.is_multiple_of(interval.get())
                    && let Some(extrapolated) =
                        ng_extrapolate([&next, &history[2], &history[1], &history[0]])
                {
                    history.clear();
                    populations = extrapolated;
                    continue;
                }
                history.pop_front();
            }
            history.push_back(next.clone());
        }
        populations = next;
    }
    Err(ExcitationError::DidNotConverge {
        iterations: max_iterations,
    })
}

fn ng_extrapolate([current, previous, older, oldest]: [&[RVector]; 4]) -> Option<Vec<RVector>> {
    // Weight by 1 / max(|x0|, floor)^2 (Olson, Auer & Buchler 1986, Section 5) so
    // optically thick excited levels are not drowned out by ground-state populations.
    const WEIGHT_FLOOR: f64 = 1e-6;
    const COND_TOL: f64 = 1e-6;
    const MAX_COEFF_L1: f64 = 20.0;

    let mut d1_sq = 0.0_f64;
    let mut d2_sq = 0.0_f64;
    let mut d1_d2 = 0.0_f64;
    let mut d0_d1 = 0.0_f64;
    let mut d0_d2 = 0.0_f64;
    for (((&x0, &x1), &x2), &x3) in current
        .iter()
        .flatten()
        .zip(previous.iter().flatten())
        .zip(older.iter().flatten())
        .zip(oldest.iter().flatten())
    {
        let scale = x0.abs().max(WEIGHT_FLOOR);
        let w = (scale * scale).recip();
        let d0 = x0 - x1;
        let d1 = d0 - (x1 - x2);
        let d2 = d0 - (x2 - x3);
        d1_sq += d1 * d1 * w;
        d2_sq += d2 * d2 * w;
        d1_d2 += d1 * d2 * w;
        d0_d1 += d0 * d1 * w;
        d0_d2 += d0 * d2 * w;
    }

    // Order-1 (Aitken) Ng fallback when two-mode normal equations are nearly collinear.
    let aitken = || -> Option<[f64; 2]> {
        if d1_sq <= 0.0 {
            return None;
        }
        let a1 = d0_d1 / d1_sq;
        (a1.is_finite() && (-MAX_COEFF_L1..=1.0).contains(&a1)).then_some([a1, 0.0])
    };

    let diag_prod = d1_sq * d2_sq;
    let det = diag_prod - d1_d2 * d1_d2;
    let [a, b] = if det > COND_TOL * diag_prod {
        let a = (d0_d1 * d2_sq - d0_d2 * d1_d2) / det;
        let b = (d1_sq * d0_d2 - d1_d2 * d0_d1) / det;
        if a.is_finite() && b.is_finite() && a.abs() + b.abs() <= MAX_COEFF_L1 {
            [a, b]
        } else {
            aitken()?
        }
    } else {
        aitken()?
    };

    current
        .iter()
        .zip(previous)
        .zip(older)
        .map(|((current, previous), older)| {
            let mut fractions = RVector::from_iter(
                current
                    .iter()
                    .zip(previous)
                    .zip(older)
                    .map(|((&x0, &x1), &x2)| x0 + a * (x1 - x0) + b * (x2 - x0)),
            );
            let total = fractions.sum();
            if total == 0.0 || fractions.iter().any(|v| !(0.0..=1.0).contains(v)) {
                return None;
            }
            fractions /= total;
            Some(fractions)
        })
        .collect()
}

/// Radiative rate contributions from an ordinary or diagonal-ALI transition.
#[derive(Clone, Copy, Debug)]
pub struct RadiativeRates {
    upper: usize,
    lower: usize,
    downward: f64,
    stimulated: f64,
}

impl From<RadiativeCoupling> for RadiativeRates {
    fn from(line: RadiativeCoupling) -> Self {
        Self {
            upper: line.upper,
            lower: line.lower,
            downward: line.einstein_a * (1.0 + line.photon_occupation),
            stimulated: line.einstein_a * line.photon_occupation,
        }
    }
}

impl From<AliTransition> for RadiativeRates {
    fn from(line: AliTransition) -> Self {
        Self {
            upper: line.upper,
            lower: line.lower,
            downward: line.einstein_a * (line.escape_fraction + line.effective_occupation),
            stimulated: line.einstein_a * line.effective_occupation,
        }
    }
}

#[derive(Clone, Debug, Default)]
struct EquilibriumWorkspace {
    rates: RMatrix,
    visited: Vec<bool>,
    pending: Vec<usize>,
    closed: Vec<(usize, f64, f64)>,
    jump: RMatrix,
    jump_pop: Vec<f64>,
    ratios: Vec<(f64, i32)>,
    unnormalized: Vec<f64>,
}

impl EquilibriumWorkspace {
    fn new(levels: usize) -> Self {
        Self {
            rates: RMatrix::zeros((levels, levels)),
            visited: Vec::with_capacity(levels),
            pending: Vec::with_capacity(levels),
            closed: Vec::with_capacity(levels),
            jump: RMatrix::zeros((0, 0)),
            jump_pop: Vec::with_capacity(levels),
            ratios: Vec::with_capacity(levels),
            unnormalized: Vec::with_capacity(levels),
        }
    }
}

fn solve_with_rates(
    levels: &[Level],
    collisions: &RMatrix,
    lines: impl Iterator<Item = RadiativeRates>,
    population: &mut RVector,
    ws: &mut EquilibriumWorkspace,
) -> Result<(), ExcitationError> {
    let n = levels.len();
    if n == 0 || collisions.dim() != (n, n) {
        return Err(ExcitationError::InvalidLevelMatrix {
            levels: n,
            shape: collisions.dim(),
        });
    }
    if ws.rates.dim() != (n, n) {
        ws.rates = RMatrix::zeros((n, n));
    }
    ws.rates.assign(collisions);
    for line in lines {
        let (u, l) = (line.upper, line.lower);
        if u >= n || l >= n {
            return Err(ExcitationError::TransitionOutOfRange {
                upper: u,
                lower: l,
                levels: n,
            });
        }
        ws.rates[[u, l]] += line.downward;
        ws.rates[[l, u]] += line.stimulated * (levels[u].weight / levels[l].weight);
    }
    // Self-rates never enter the population balance.
    ws.rates.diag_mut().fill(0.0);
    if !ws.rates.iter().all(|&rate| rate.is_finite() && rate >= 0.0) {
        return Err(ExcitationError::InvalidTransitionRate);
    }
    stationary_populations_with(population, ws)
}

// Follow directed transitions. In reverse, this marks levels that can feed the seed.
fn mark_reachable(
    rates: &RMatrix,
    seed: usize,
    reverse: bool,
    visited: &mut [bool],
    pending: &mut Vec<usize>,
) {
    pending.clear();
    pending.push(seed);
    visited[seed] = true;
    while let Some(i) = pending.pop() {
        let edges = if reverse {
            rates.column(i)
        } else {
            rates.row(i)
        };
        for (j, &rate) in edges.iter().enumerate() {
            if rate > 0.0 && !visited[j] {
                visited[j] = true;
                pending.push(j);
            }
        }
    }
}

const GTH_BLOCK_SIZE: usize = 24;
const GTH_DENSE_THRESHOLD: usize = 32;

fn populate_closed_class(ws: &mut EquilibriumWorkspace) -> Result<(), ExcitationError> {
    let n = ws.rates.nrows();
    ws.visited.resize(n, false);
    ws.visited.fill(false);
    let mut anchor = 0;
    // The last reverse-search root belongs to the unique closed class if one exists.
    for i in 0..n {
        if !ws.visited[i] {
            anchor = i;
            mark_reachable(&ws.rates, i, true, &mut ws.visited, &mut ws.pending);
        }
    }
    ws.visited.fill(false);
    mark_reachable(&ws.rates, anchor, true, &mut ws.visited, &mut ws.pending);
    if !ws.visited.iter().all(|&v| v) {
        return Err(ExcitationError::MultipleClosedClasses);
    }
    ws.visited.fill(false);
    mark_reachable(&ws.rates, anchor, false, &mut ws.visited, &mut ws.pending);
    ws.closed.clear();
    for (i, &in_class) in ws.visited.iter().enumerate() {
        if !in_class {
            continue;
        }
        let row = ws.rates.row(i);
        let row_max = row.iter().copied().fold(0.0_f64, f64::max);
        let scaled_sum = if row_max > 0.0 {
            row.iter().map(|&rate| rate / row_max).sum()
        } else {
            0.0
        };
        ws.closed.push((i, row_max, scaled_sum));
    }
    // Place states with smaller total outgoing rates first so high-energy
    // states with fast downward transitions are eliminated first.
    ws.closed
        .sort_by(|a, b| (a.1.ln() + a.2.ln()).total_cmp(&(b.1.ln() + b.2.ln())));
    Ok(())
}

fn split_pow2(mut value: f64) -> (f64, i32) {
    const POW2_64: f64 = f64::from_bits((1023 + 64_u64) << 52);
    let mut subnormal_shift = 0_i32;
    if value < f64::MIN_POSITIVE {
        value *= POW2_64;
        subnormal_shift = -64;
    }
    let bits = value.to_bits();
    let raw_exp = ((bits >> 52) & 0x7ff) as u16;
    let exp = i32::from(raw_exp) - 1022 + subnormal_shift;
    let mantissa = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | (1022_u64 << 52));
    (mantissa, exp)
}

fn scale_pow2(mut value: f64, mut shift: i32) -> f64 {
    if shift < -1074 {
        return 0.0;
    }
    while shift < -1022 {
        value *= 2.0_f64.powi(-512);
        shift += 512;
    }
    while shift > 1023 {
        value *= 2.0_f64.powi(512);
        shift -= 512;
    }
    value * 2.0_f64.powi(shift)
}

fn eliminate_panel(
    matrix: &mut [f64],
    dim: usize,
    start: usize,
    end: usize,
) -> Result<usize, ExcitationError> {
    let mut nnz_panel = 0_usize;
    for k in (start.max(1)..end).rev() {
        let row_k_start = k * dim;
        let outgoing: f64 = matrix[row_k_start..row_k_start + k].iter().sum();
        if !outgoing.is_finite() || outgoing <= 0.0 {
            return Err(ExcitationError::UnresolvedPopulations);
        }
        let (head, tail) = matrix.split_at_mut(row_k_start);
        let row_k = &tail[..k];
        for i in start..k {
            let row_i = &mut head[i * dim..(i + 1) * dim];
            let incoming = row_i[k];
            if incoming > 0.0 {
                let weight = incoming / outgoing;
                if !weight.is_finite() {
                    return Err(ExcitationError::UnresolvedPopulations);
                }
                row_i[k] = weight;
                for (dst, &src) in row_i[..k].iter_mut().zip(row_k) {
                    *dst += weight * src;
                }
            }
        }
        for i in 0..start {
            let row_i = &mut head[i * dim..(i + 1) * dim];
            let incoming = row_i[k];
            if incoming > 0.0 {
                let weight = incoming / outgoing;
                if !weight.is_finite() {
                    return Err(ExcitationError::UnresolvedPopulations);
                }
                row_i[k] = weight;
                nnz_panel += 1;
                for (dst, &src) in row_i[start..k].iter_mut().zip(&row_k[start..k]) {
                    *dst += weight * src;
                }
            }
        }
    }
    Ok(nnz_panel)
}

fn update_leading_block(
    matrix: &mut RMatrix,
    start: usize,
    panel_width: usize,
    nnz_panel: usize,
) -> Result<(), ExcitationError> {
    if start >= GTH_DENSE_THRESHOLD && nnz_panel * 4 >= start * panel_width {
        let (mut top, bottom) = matrix.view_mut().split_at(Axis(0), start);
        let (mut leading, right) = top.view_mut().split_at(Axis(1), start);
        let left = right.slice(s![.., ..panel_width]);
        let bottom_panel = bottom.slice(s![..panel_width, ..start]);
        general_mat_mul(1.0, &left, &bottom_panel, 1.0, &mut leading);
        return Ok(());
    }
    let dim = matrix.ncols();
    let slice = matrix
        .as_slice_mut()
        .ok_or(ExcitationError::UnresolvedPopulations)?;
    let (top, bottom) = slice.split_at_mut(start * dim);
    for p in 0..panel_width {
        let col = start + p;
        let row_p = &bottom[p * dim..p * dim + start];
        for i in 0..start {
            let row_i = &mut top[i * dim..(i + 1) * dim];
            let weight = row_i[col];
            if weight > 0.0 {
                for (dst, &src) in row_i[..start].iter_mut().zip(row_p) {
                    *dst += weight * src;
                }
            }
        }
    }
    Ok(())
}

fn back_substitute(matrix: &[f64], dim: usize, pop: &mut Vec<f64>) -> Result<(), ExcitationError> {
    pop.resize(dim, 0.0);
    pop.fill(0.0);
    pop[0] = 1.0;
    let mut peak = 1.0_f64;
    for k in 1..dim {
        let mut sum = 0.0_f64;
        for (j, &pj) in pop[..k].iter().enumerate() {
            sum += pj * matrix[j * dim + k];
        }
        pop[k] = sum;
        if sum > peak {
            peak = sum;
            if peak > 1e100 {
                for value in &mut pop[..=k] {
                    *value /= peak;
                }
                peak = 1.0;
            }
        }
    }
    if !(pop.iter().all(|&value| value.is_finite() && value >= 0.0) && peak > 0.0) {
        return Err(ExcitationError::UnresolvedPopulations);
    }
    let mut total = 0.0_f64;
    for value in pop.as_mut_slice() {
        *value /= peak;
        total += *value;
    }
    if !total.is_finite() || total <= 0.0 {
        return Err(ExcitationError::UnresolvedPopulations);
    }
    for value in pop.as_mut_slice() {
        *value /= total;
    }
    Ok(())
}

// Subtraction-free Grassmann-Taksar-Heyman elimination on the embedded jump
// chain of the closed class preserves entrywise relative accuracy, avoids
// intermediate overflow at extreme rate scales, and guarantees nonnegativity.
fn stationary_populations_with(
    population: &mut RVector,
    ws: &mut EquilibriumWorkspace,
) -> Result<(), ExcitationError> {
    populate_closed_class(ws)?;
    let dim = ws.closed.len();
    population.fill(0.0);
    if dim == 1 {
        population[ws.closed[0].0] = 1.0;
        return Ok(());
    }

    if ws.jump.dim() != (dim, dim) {
        ws.jump = RMatrix::zeros((dim, dim));
    }
    {
        let slice = ws
            .jump
            .as_slice_mut()
            .ok_or(ExcitationError::UnresolvedPopulations)?;
        for (row, &(i, row_max, scaled_sum)) in ws.closed.iter().enumerate() {
            if !row_max.is_finite()
                || row_max <= 0.0
                || !scaled_sum.is_finite()
                || scaled_sum <= 0.0
            {
                return Err(ExcitationError::UnresolvedPopulations);
            }
            let dst = &mut slice[row * dim..(row + 1) * dim];
            for (col, &(j, _, _)) in ws.closed.iter().enumerate() {
                dst[col] = (ws.rates[[i, j]] / row_max) / scaled_sum;
            }
        }
    }

    let mut end = dim;
    while end > 1 {
        let mut start = end.saturating_sub(GTH_BLOCK_SIZE);
        if start < GTH_DENSE_THRESHOLD {
            start = 0;
        }
        let nnz_panel = {
            let slice = ws
                .jump
                .as_slice_mut()
                .ok_or(ExcitationError::UnresolvedPopulations)?;
            eliminate_panel(slice, dim, start, end)?
        };
        if start > 0 && nnz_panel > 0 {
            update_leading_block(&mut ws.jump, start, end - start, nnz_panel)?;
        }
        end = start;
    }

    let slice = ws
        .jump
        .as_slice()
        .ok_or(ExcitationError::UnresolvedPopulations)?;
    back_substitute(slice, dim, &mut ws.jump_pop)?;

    // Convert embedded jump-chain weights back to continuous-time populations
    // via pi_i proportional to jump_pop_i / (row_max_i * scaled_sum_i).
    ws.ratios.clear();
    let mut max_exp = i32::MIN;
    for (&weight, &(_, row_max, scaled_sum)) in ws.jump_pop.iter().zip(&ws.closed) {
        let scaled_weight = weight / scaled_sum;
        if scaled_weight == 0.0 {
            ws.ratios.push((0.0, 0));
            continue;
        }
        let (wm, we) = split_pow2(scaled_weight);
        let (mm, me) = split_pow2(row_max);
        let ratio = wm / mm;
        let exp = we - me;
        max_exp = max_exp.max(exp);
        ws.ratios.push((ratio, exp));
    }
    if max_exp == i32::MIN {
        return Err(ExcitationError::UnresolvedPopulations);
    }

    let mut total = 0.0_f64;
    ws.unnormalized.clear();
    for &(mantissa, exp) in &ws.ratios {
        let value = if mantissa == 0.0 {
            0.0
        } else {
            scale_pow2(mantissa, exp - max_exp)
        };
        total += value;
        ws.unnormalized.push(value);
    }
    if !total.is_finite() || total <= 0.0 {
        return Err(ExcitationError::UnresolvedPopulations);
    }
    for (&(i, _, _), &value) in ws.closed.iter().zip(&ws.unnormalized) {
        population[i] = value / total;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use codata::aliases::{C_CGS, H_CGS};
    use planetes_ext::physics::Blackbody;
    use planetes_ext::physics::photon_occupation;
    use planetes_ext::types::{RMatrix, RVector};
    use spectre::database::{Energy, Level};

    use super::{EquilibriumWorkspace, RadiativeCoupling};
    use super::{EscapeGeometry, ExcitationMethod, IterationMethod};
    use super::{
        escape_probability_equilibrium, net_radiative_cooling, stationary_populations_with,
        statistical_equilibrium,
    };
    use crate::line::DopplerWidth;

    fn solve_rates(rates: &RMatrix) -> Result<RVector, super::ExcitationError> {
        let n = rates.nrows();
        let mut ws = EquilibriumWorkspace::new(n);
        ws.rates.assign(rates);
        let mut pop = RVector::zeros(n);
        stationary_populations_with(&mut pop, &mut ws)?;
        Ok(pop)
    }

    #[test]
    fn selectors_match_benchmark_regimes() {
        assert_eq!(
            ExcitationMethod::select(100.0, 0.001),
            ExcitationMethod::Lte
        );
        assert_eq!(ExcitationMethod::select(10.0, 10.0), ExcitationMethod::Lte);
        assert_eq!(
            ExcitationMethod::select(0.1, 0.005),
            ExcitationMethod::OpticallyThin
        );
        assert_eq!(
            ExcitationMethod::select(0.1, 5.0),
            ExcitationMethod::EscapeProbability
        );

        assert_eq!(
            IterationMethod::select(0.5, 0.01),
            IterationMethod::LambdaIteration {
                ng_interval: NonZeroUsize::new(4)
            }
        );
        assert_eq!(
            IterationMethod::select(100.0, 0.01),
            IterationMethod::DiagonalAli {
                ng_interval: NonZeroUsize::new(8)
            }
        );
        assert_eq!(
            IterationMethod::select(1000.0, 1e-3),
            IterationMethod::DiagonalAli { ng_interval: None }
        );
        assert_eq!(
            IterationMethod::select(100.0, 0.01).ng_interval(),
            NonZeroUsize::new(8)
        );
    }

    #[test]
    fn reversed_trace_ladder_preserves_relative_accuracy() {
        let n = 80;
        let temperature = 15.0_f64;
        let mut rates = RMatrix::zeros((n, n));
        let energy = |idx: usize| 50.0 * f64::from(u32::try_from(n - 1 - idx).unwrap());
        for i in 0..n {
            for j in (i + 1)..n {
                let de = energy(i) - energy(j);
                let down = 1e-3 / f64::from(u32::try_from(j - i).unwrap()).powi(2);
                rates[[i, j]] = down;
                rates[[j, i]] = down * (-de / temperature).exp();
            }
        }
        let solved = solve_rates(&rates).unwrap();
        let mut exact: Vec<f64> = (0..n).map(|i| (-energy(i) / temperature).exp()).collect();
        let total: f64 = exact.iter().sum();
        for value in &mut exact {
            *value /= total;
        }
        for (got, expected) in solved.iter().zip(&exact) {
            assert!(*got >= 0.0);
            if *expected > 1e-290 {
                assert!((got - expected).abs() <= 1e-12 * expected);
            }
        }
    }

    #[test]
    fn transient_level_gets_zero_and_disconnected_errors() {
        let mut rates = RMatrix::zeros((3, 3));
        rates[[0, 1]] = 2.0;
        rates[[1, 2]] = 1.0;
        rates[[2, 1]] = 3.0;
        let solved = solve_rates(&rates).unwrap();
        assert_eq!(solved[0], 0.0);
        assert!((solved[1] - 0.75).abs() < 1e-15);
        assert!((solved[2] - 0.25).abs() < 1e-15);

        let disconnected = RMatrix::zeros((2, 2));
        assert!(solve_rates(&disconnected).is_err());
    }

    #[test]
    fn net_radiative_cooling_matches_collisional_balance_and_sign() {
        let levels = [
            Level {
                energy: Energy::from_wavenumber_cm_inv(0.0),
                weight: 1.0,
            },
            Level {
                energy: Energy::from_wavenumber_cm_inv(3.34),
                weight: 2.0,
            },
        ];
        let freq_hz = C_CGS * 3.34;
        let energy_erg = H_CGS * freq_hz;
        let rad_field = Blackbody::new(25.0);
        let lines = [RadiativeCoupling {
            upper: 1,
            lower: 0,
            einstein_a: 2e-5,
            photon_occupation: photon_occupation(freq_hz, rad_field.b_nu(freq_hz)),
        }];
        let width = DopplerWidth::from_b(2e4).unwrap();

        for (t_gas, expected_sign) in [(10.0, -1.0), (25.0, 0.0), (100.0, 1.0)] {
            let mut collisions = RMatrix::zeros((2, 2));
            let c_ul = 3e-6;
            let c_lu = c_ul * 2.0 * (-3.34 * codata::SECOND_RADIATION_CONSTANT_CGS / t_gas).exp();
            collisions[[1, 0]] = c_ul;
            collisions[[0, 1]] = c_lu;

            // Optically thin check
            let thin = statistical_equilibrium(&levels, &collisions, &lines).unwrap();
            let rad_cool =
                net_radiative_cooling(&levels, &lines, thin.as_slice().unwrap(), None).unwrap();
            let coll_cool = energy_erg * (thin[0] * c_lu - thin[1] * c_ul);
            let thin_gross = energy_erg * (thin[0] * c_lu + thin[1] * c_ul);
            assert!((rad_cool - coll_cool).abs() <= 1e-12 * thin_gross);
            if expected_sign == 0.0 {
                assert!(rad_cool.abs() <= 1e-8 * energy_erg * 2e-5);
            } else {
                assert!(rad_cool * expected_sign > 0.0);
            }

            // Trapped slab check
            let sol = escape_probability_equilibrium(
                &levels,
                &collisions,
                &lines,
                1e15,
                width,
                EscapeGeometry::PlaneParallelSlab,
            )
            .unwrap();
            let trapped_rad = net_radiative_cooling(
                &levels,
                &lines,
                sol.populations.as_slice().unwrap(),
                Some((
                    sol.optical_depths.as_slice().unwrap(),
                    EscapeGeometry::PlaneParallelSlab,
                )),
            )
            .unwrap();
            let collisional_rate =
                energy_erg * (sol.populations[0] * c_lu - sol.populations[1] * c_ul);
            let gross_rate = energy_erg * (sol.populations[0] * c_lu + sol.populations[1] * c_ul);
            assert!((trapped_rad - collisional_rate).abs() <= 1e-6 * gross_rate);
            if expected_sign == 0.0 {
                assert!(trapped_rad.abs() <= 1e-8 * energy_erg * 2e-5);
            } else {
                assert!(trapped_rad * expected_sign > 0.0);
            }

            // Warm-start workspace check: matches cold-start cooling and converges in 1 iter on small step.
            let mut ws = super::EscapeProbabilityWorkspace::new(2, 1);
            let mut pops = RVector::zeros(0);
            let cold_iters = ws
                .solve_warm(
                    &levels,
                    &collisions,
                    &lines,
                    1e15,
                    width,
                    EscapeGeometry::PlaneParallelSlab,
                    &mut pops,
                )
                .unwrap();
            assert!(cold_iters >= 1);
            let warm_rad = net_radiative_cooling(
                &levels,
                &lines,
                pops.as_slice().unwrap(),
                Some((ws.optical_depths(), EscapeGeometry::PlaneParallelSlab)),
            )
            .unwrap();
            assert!((warm_rad - trapped_rad).abs() <= 1e-5 * gross_rate);

            // Re-solving from converged populations finishes in 1 solve.
            let warm_iters = ws
                .solve_warm(
                    &levels,
                    &collisions,
                    &lines,
                    1e15,
                    width,
                    EscapeGeometry::PlaneParallelSlab,
                    &mut pops,
                )
                .unwrap();
            assert_eq!(warm_iters, 1);
        }
    }

    #[test]
    fn ng_extrapolate_handles_single_mode_slow_decay_without_overshoot() {
        let target = [0.9996_f64, 0.0004_f64];
        let lam = 0.7_f64;
        let step = |k: i32, eps: f64| {
            let p1 = target[1] + 2e-4 * lam.powi(k) + eps;
            RVector::from_vec(vec![1.0 - p1, p1])
        };
        let x3 = vec![step(0, 0.0)];
        let x2 = vec![step(1, 1e-9)];
        let x1 = vec![step(2, -1e-9)];
        let x0 = vec![step(3, 1e-9)];
        let ext = super::ng_extrapolate([&x0, &x1, &x2, &x3]).expect("ng should succeed");
        let err_before = (x0[0][1] - target[1]).abs();
        let err_after = (ext[0][1] - target[1]).abs();
        assert!(
            err_after < 0.05 * err_before,
            "expected strong acceleration, got before={err_before:.3e} after={err_after:.3e}"
        );
    }
}
