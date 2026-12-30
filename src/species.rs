//! Prepared radiative species, collision partners, and collisional rate matrices.

use codata::PLANCK_CONSTANT_CGS;
use codata::aliases::C_CGS;
use planetes_ext::interp::linear;
use planetes_ext::physics::photon_occupation;
use planetes_ext::types::{RMatrix, RVector};
use spectre::database::Level;
use spectre::database::lamda::LamdaData;
use thiserror::Error;

use crate::excitation::{EscapeGeometry, ExcitationError, ExcitationMethod};
use crate::excitation::{EscapeProbabilitySolution, RadiativeCoupling};
use crate::excitation::{
    escape_probability_equilibrium, lte_populations, net_radiative_cooling, statistical_equilibrium,
};
use crate::line::{DopplerWidth, LineCoefficients};
use crate::observable::LineObservables;
use crate::observable::slab_line_observables;

/// Errors returned when preparing a radiative species or building collision rate matrices.
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum SpeciesError {
    #[error("species must contain at least one energy level")]
    EmptyLevels,

    #[error("transition {transition} references invalid 1-based level ID {level_id}")]
    InvalidLevelId { transition: usize, level_id: usize },

    #[error("collisional transition {upper} -> {lower} is out of range for {levels} levels")]
    InvalidLevelIndex {
        upper: usize,
        lower: usize,
        levels: usize,
    },

    #[error("collision partner temperature grid must not be empty")]
    EmptyTemperatureGrid,

    #[error(
        "collisional transition {upper} -> {lower} has {coefficients} rate coefficients for {temperatures} temperatures"
    )]
    CoefficientLengthMismatch {
        upper: usize,
        lower: usize,
        coefficients: usize,
        temperatures: usize,
    },

    #[error("transition index {index} is out of range for {count} radiative transitions")]
    TransitionOutOfRange { index: usize, count: usize },

    #[error("expected {expected} level populations, got {actual}")]
    PopulationCountMismatch { expected: usize, actual: usize },
}

/// Convention used to assign rest frequencies to radiative transitions from a
/// spectroscopic catalogue.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FrequencyConvention {
    /// Derive $\nu_0 = c(\tilde{\nu}_u - \tilde{\nu}_l)$ from the level energies,
    /// preserving exact consistency with Boltzmann factors and detailed balance.
    #[default]
    EnergyGap,
    /// Use the catalogue's tabulated transition frequency.
    Tabulated,
}

/// One radiative transition of a prepared [`Species`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transition {
    /// Zero-based upper level index into [`Species::levels`].
    pub upper: usize,
    /// Zero-based lower level index into [`Species::levels`].
    pub lower: usize,
    /// Spontaneous emission rate $A_{ul}$ in $\mathrm{s^{-1}}$.
    pub einstein_a: f64,
    /// Rest frequency $\nu_0$ in $\mathrm{Hz}$ under the chosen [`FrequencyConvention`].
    pub frequency_hz: f64,
}

impl Transition {
    /// Einstein stimulated-emission coefficient
    /// $B_{ul} = c^{2} A_{ul} / (2 h \nu_{0}^{3})$ in CGS specific-intensity units
    /// ($\mathrm{cm^{2}\,erg^{-1}\,Hz\,sr}$).
    #[must_use]
    pub fn einstein_b_ul(self) -> f64 {
        self.einstein_a / ((2.0 * PLANCK_CONSTANT_CGS / C_CGS.powi(2)) * self.frequency_hz.powi(3))
    }
}

/// Thermal para- and ortho-$\mathrm{H_2}$ number densities in the input unit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct H2SpinDensities {
    /// Para-$\mathrm{H_2}$ number density.
    pub para: f64,
    /// Ortho-$\mathrm{H_2}$ number density.
    pub ortho: f64,
}

/// Approximate thermal para- and ortho-$\mathrm{H_2}$ densities, in the units
/// of `total`.
///
/// Use this for spin-resolved collision tables when only the total
/// $\mathrm{H_2}$ density is known. The energy gap between $J=1$ and $J=0$ is
/// $\Delta E/k_\mathrm{B}=170.6\,\mathrm{K}$ with nuclear-spin statistical
/// weights $9$ and $1$, capped at the high-temperature ortho/para limit of $3$.
/// See <https://doi.org/10.1016/j.crhy.2005.03.002>.
#[must_use]
pub fn h2_spin_densities(total: f64, temperature_k: f64) -> H2SpinDensities {
    let ratio = (9.0 * (-170.6 / temperature_k).exp()).min(3.0);
    let para = total / (1.0 + ratio);
    H2SpinDensities {
        para,
        ortho: para * ratio,
    }
}

/// Steady-state para- and ortho-$\mathrm{H_2}$ densities under proton-exchange
/// equilibrium, in the units of `total`.
///
/// Follows [Gerlich (1990)](https://scixplorer.org/abs/1990JChPh..92.2377G),
/// clamped between a floor of $10^{-3}$
/// ([Faure et al. 2013](https://scixplorer.org/abs/2013ApJ...770L...2F)) and
/// the high-temperature ortho/para limit of $3$.
#[must_use]
pub fn h2_spin_densities_gerlich(total: f64, temperature_k: f64) -> H2SpinDensities {
    const TEMPS: [f64; 16] = [
        10.0, 30.0, 50.0, 70.0, 90.0, 110.0, 130.0, 150.0, 170.0, 190.0, 210.0, 230.0, 250.0,
        270.0, 290.0, 310.0,
    ];
    const RATIOS: [f64; 16] = [
        0.0, 0.033, 0.3049, 0.8316, 1.431, 1.879, 2.301, 2.612, 2.716, 2.774, 2.8929, 2.955, 2.873,
        2.887, 2.918, 2.915,
    ];
    let ratio = if temperature_k < 10.0 {
        0.0
    } else if temperature_k < 100.0 {
        9.35 * (-169.4 / temperature_k).exp()
    } else if temperature_k <= 309.0 {
        let i = TEMPS
            .partition_point(|&x| x <= temperature_k)
            .clamp(1, TEMPS.len() - 1);
        let w = (temperature_k - TEMPS[i - 1]) / (TEMPS[i] - TEMPS[i - 1]);
        RATIOS[i - 1] + w * (RATIOS[i] - RATIOS[i - 1])
    } else {
        3.0
    };
    let ratio = ratio.clamp(1e-3, 3.0);
    H2SpinDensities {
        para: total / (1.0 + ratio),
        ortho: total * ratio / (1.0 + ratio),
    }
}

/// Downward collisional rate coefficients ($\mathrm{cm^{3}\,s^{-1}}$) on a
/// partner's temperature grid.
#[derive(Clone, Copy, Debug)]
pub struct CollisionalTransition<'a> {
    pub upper: usize,
    pub lower: usize,
    pub coefficients: &'a [f64],
}

/// One collision partner's number density ($\mathrm{cm^{-3}}$) and rate table.
/// Supply each downward transition once per partner.
#[derive(Clone, Copy, Debug)]
pub struct CollisionPartner<'a> {
    pub density: f64,
    pub temperatures_k: &'a [f64],
    pub transitions: &'a [CollisionalTransition<'a>],
}

/// Builds the collisional rate matrix $C_{ij}$ in $\mathrm{s^{-1}}$, indexed
/// by `[initial_level, final_level]`.
///
/// Its diagonal is zero and a row sum gives the inverse collisional lifetime.
/// Downward coefficients interpolate linearly in temperature and hold their
/// endpoint values outside the grid. Upward rates follow detailed balance.
///
/// # Errors
/// Returns [`SpeciesError`] if a partner has an empty temperature grid, an
/// out-of-range level index, or a rate-coefficient slice whose length differs
/// from its temperature grid.
pub fn collision_rate_matrix(
    levels: &[Level],
    temperature_k: f64,
    partners: &[CollisionPartner<'_>],
) -> Result<RMatrix, SpeciesError> {
    let mut rates = RMatrix::zeros((levels.len(), levels.len()));
    for partner in partners {
        let grid = partner.temperatures_k;
        if grid.is_empty() {
            return Err(SpeciesError::EmptyTemperatureGrid);
        }
        for transition in partner.transitions {
            let (u, l) = (transition.upper, transition.lower);
            let k = transition.coefficients;
            if u >= levels.len() || l >= levels.len() {
                return Err(SpeciesError::InvalidLevelIndex {
                    upper: u,
                    lower: l,
                    levels: levels.len(),
                });
            }
            if k.len() != grid.len() {
                return Err(SpeciesError::CoefficientLengthMismatch {
                    upper: u,
                    lower: l,
                    coefficients: k.len(),
                    temperatures: grid.len(),
                });
            }
            accumulate_collision_pair(
                &mut rates,
                levels,
                temperature_k,
                partner.density,
                grid,
                u,
                l,
                k,
            );
        }
    }
    Ok(rates)
}

#[inline]
fn temperature_bracket(temperature_k: f64, grid: &[f64]) -> (usize, usize, f64) {
    let last = grid.len() - 1;
    if last == 0 || temperature_k <= grid[0] {
        return (0, 0, 0.0);
    }
    if temperature_k >= grid[last] {
        return (last, last, 0.0);
    }
    let hi = grid.partition_point(|&t| t < temperature_k).clamp(1, last);
    let lo = hi - 1;
    let span = grid[hi] - grid[lo];
    let frac = if span > 0.0 {
        (temperature_k - grid[lo]) / span
    } else {
        0.0
    };
    (lo, hi, frac)
}

#[allow(clippy::too_many_arguments)]
fn accumulate_collision_pair(
    rates: &mut RMatrix,
    levels: &[Level],
    temperature_k: f64,
    density: f64,
    grid: &[f64],
    u: usize,
    l: usize,
    coefficients: &[f64],
) {
    let downward = density * linear(temperature_k, grid, coefficients);
    let gap_k = codata::SECOND_RADIATION_CONSTANT_CGS
        * (levels[u].energy.as_wavenumber_cm_inv() - levels[l].energy.as_wavenumber_cm_inv());
    rates[[u, l]] += downward;
    rates[[l, u]] +=
        downward * (levels[u].weight / levels[l].weight) * (-gap_k / temperature_k).exp();
}

#[derive(Clone, Debug)]
struct OwnedCollisionalTransition {
    upper: usize,
    lower: usize,
    coefficients: Vec<f64>,
}

#[derive(Clone, Debug)]
struct OwnedCollisionPartner {
    name: String,
    temperatures_k: Vec<f64>,
    transitions: Vec<OwnedCollisionalTransition>,
}

/// Prepared atomic or molecular species with zero-based level indexing,
/// radiative transitions, and collisional rate tables.
#[derive(Clone, Debug)]
pub struct Species {
    name: String,
    molecular_weight: f64,
    levels: Vec<Level>,
    level_labels: Vec<String>,
    transitions: Vec<Transition>,
    partners: Vec<OwnedCollisionPartner>,
}

impl Species {
    /// Prepares a radiative species from a parsed LAMDA datafile.
    ///
    /// Maps 1-based LAMDA level identifiers onto zero-based indices, validates
    /// all radiative and collisional references once, and drops any downward
    /// collisional rows whose upper-level energy lies below the lower-level energy.
    ///
    /// # Errors
    /// Returns [`SpeciesError`] if the catalogue has no levels, references an
    /// out-of-range level identifier, or contains a malformed collision table.
    pub fn from_lamda(
        data: &LamdaData,
        convention: FrequencyConvention,
    ) -> Result<Self, SpeciesError> {
        let levels = data.levels().to_vec();
        if levels.is_empty() {
            return Err(SpeciesError::EmptyLevels);
        }
        let level_labels: Vec<String> = data
            .level_metadata()
            .iter()
            .map(|meta| meta.label.clone())
            .collect();

        let mut transitions = Vec::with_capacity(data.radset.len());
        for (index, rad) in data.radset.iter().enumerate() {
            let upper = data
                .level_index(rad.up)
                .ok_or(SpeciesError::InvalidLevelId {
                    transition: index,
                    level_id: rad.up,
                })?;
            let lower = data
                .level_index(rad.low)
                .ok_or(SpeciesError::InvalidLevelId {
                    transition: index,
                    level_id: rad.low,
                })?;
            let frequency_hz = match convention {
                FrequencyConvention::EnergyGap => {
                    C_CGS
                        * (levels[upper].energy.as_wavenumber_cm_inv()
                            - levels[lower].energy.as_wavenumber_cm_inv())
                }
                FrequencyConvention::Tabulated => rad.freq * 1e9,
            };
            transitions.push(Transition {
                upper,
                lower,
                einstein_a: rad.einst_a,
                frequency_hz,
            });
        }

        let mut partners = Vec::with_capacity(data.collsets.len());
        for (name, coll_set) in &data.collsets {
            if coll_set.temps.is_empty() {
                return Err(SpeciesError::EmptyTemperatureGrid);
            }
            let mut owned_transitions = Vec::with_capacity(coll_set.coll_transitions.len());
            for (index, ct) in coll_set.coll_transitions.iter().enumerate() {
                let upper = data
                    .level_index(ct.up)
                    .ok_or(SpeciesError::InvalidLevelId {
                        transition: index,
                        level_id: ct.up,
                    })?;
                let lower = data
                    .level_index(ct.low)
                    .ok_or(SpeciesError::InvalidLevelId {
                        transition: index,
                        level_id: ct.low,
                    })?;
                if ct.rates.len() != coll_set.temps.len() {
                    return Err(SpeciesError::CoefficientLengthMismatch {
                        upper,
                        lower,
                        coefficients: ct.rates.len(),
                        temperatures: coll_set.temps.len(),
                    });
                }
                // Downward collisional rates require E_up >= E_low for detailed balance.
                if levels[upper].energy.as_wavenumber_cm_inv()
                    < levels[lower].energy.as_wavenumber_cm_inv()
                {
                    continue;
                }
                owned_transitions.push(OwnedCollisionalTransition {
                    upper,
                    lower,
                    coefficients: ct.rates.clone(),
                });
            }
            partners.push(OwnedCollisionPartner {
                name: name.clone(),
                temperatures_k: coll_set.temps.clone(),
                transitions: owned_transitions,
            });
        }
        partners.sort_by(|left, right| left.name.cmp(&right.name));

        Ok(Self {
            name: data.name.clone(),
            molecular_weight: data.weight,
            levels,
            level_labels,
            transitions,
            partners,
        })
    }

    /// Species name as recorded in the catalogue.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Molecular or atomic weight in atomic mass units ($\mathrm{u}$).
    #[must_use]
    pub fn molecular_weight(&self) -> f64 {
        self.molecular_weight
    }

    /// Energy levels in zero-based order.
    #[must_use]
    pub fn levels(&self) -> &[Level] {
        &self.levels
    }

    /// Quantum-number labels of each level in zero-based order, as recorded in the catalogue.
    #[must_use]
    pub fn level_labels(&self) -> &[String] {
        &self.level_labels
    }

    /// Radiative transitions in catalogue order.
    #[must_use]
    pub fn transitions(&self) -> &[Transition] {
        &self.transitions
    }

    /// Einstein absorption coefficient $B_{lu} = (g_{u} / g_{l}) B_{ul}$ for radiative
    /// transition `transition`, in CGS specific-intensity units
    /// ($\mathrm{cm^{2}\,erg^{-1}\,Hz\,sr}$).
    ///
    /// # Errors
    /// Returns [`SpeciesError::TransitionOutOfRange`] if `transition` is out of range.
    pub fn einstein_b_lu(&self, transition: usize) -> Result<f64, SpeciesError> {
        let t = self
            .transitions
            .get(transition)
            .ok_or(SpeciesError::TransitionOutOfRange {
                index: transition,
                count: self.transitions.len(),
            })?;
        Ok(t.einstein_b_ul() * (self.levels[t.upper].weight / self.levels[t.lower].weight))
    }

    /// Names of collision partners present in the species' rate tables.
    pub fn partner_names(&self) -> impl Iterator<Item = &str> {
        self.partners.iter().map(|partner| partner.name.as_str())
    }

    /// Returns whether at least one collision partner present in this species'
    /// rate tables has a positive density in `partner_densities`.
    #[must_use]
    pub fn has_any_partner(&self, partner_densities: &[(&str, f64)]) -> bool {
        self.partners.iter().any(|partner| {
            partner_densities
                .iter()
                .any(|&(name, density)| name == partner.name && density > 0.0)
        })
    }

    /// Selects a local [`ExcitationMethod`] across all `relevant_transitions` and
    /// thermally populated transitions (upper or lower LTE fractional population
    /// $\ge 10^{-4}$), applying [`ExcitationMethod::select`] to each transition's
    /// downward collision-to-$A_{ul}$ ratio and LTE line-center optical depth
    /// $\alpha_{0} L$.
    #[must_use]
    pub fn select_excitation_method(
        &self,
        collisions: &RMatrix,
        lte: &[f64],
        number_density: f64,
        length_scale_cm: f64,
        width: DopplerWidth,
        relevant_transitions: &[usize],
    ) -> ExcitationMethod {
        const POPULATION_FLOOR: f64 = 1e-4;

        let n_levels = self.levels.len();
        let mut needs_optically_thin = false;
        let mut checked_any = false;

        for (itr, tr) in self.transitions.iter().enumerate() {
            let is_relevant = relevant_transitions.contains(&itr)
                || lte[tr.lower] >= POPULATION_FLOOR
                || lte[tr.upper] >= POPULATION_FLOOR;
            if !is_relevant {
                continue;
            }
            checked_any = true;

            let tau = if number_density > 0.0 && length_scale_cm > 0.0 {
                let weight_ratio = self.levels[tr.upper].weight / self.levels[tr.lower].weight;
                let center = LineCoefficients::from_populations(
                    tr.frequency_hz,
                    tr.einstein_a,
                    weight_ratio,
                    number_density * lte[tr.upper],
                    number_density * lte[tr.lower],
                    width,
                );
                center.absorption * length_scale_cm
            } else {
                0.0
            };
            let c_down: f64 = (0..n_levels)
                .filter(|&j| j < tr.upper)
                .map(|j| collisions[[tr.upper, j]])
                .sum();
            let ratio = if tr.einstein_a > 0.0 {
                c_down / tr.einstein_a
            } else {
                f64::INFINITY
            };

            match ExcitationMethod::select(ratio, tau) {
                ExcitationMethod::EscapeProbability => return ExcitationMethod::EscapeProbability,
                ExcitationMethod::OpticallyThin => needs_optically_thin = true,
                ExcitationMethod::Lte => {}
            }
        }

        if !checked_any || !needs_optically_thin {
            ExcitationMethod::Lte
        } else {
            ExcitationMethod::OpticallyThin
        }
    }

    /// Fractional LTE populations at `temperature_k` ($\mathrm{K}$).
    #[must_use]
    pub fn lte_populations(&self, temperature_k: f64) -> Vec<f64> {
        lte_populations(&self.levels, temperature_k)
    }

    /// Builds the collisional rate matrix $C_{ij}$ ($\mathrm{s^{-1}}$) at
    /// `temperature_k` ($\mathrm{K}$) for the supplied `(partner_name, density_cm_3)`
    /// pairs. Partners absent from this species' collision tables are ignored.
    #[must_use]
    pub fn collision_rate_matrix(
        &self,
        temperature_k: f64,
        partner_densities: &[(&str, f64)],
    ) -> RMatrix {
        let mut rates = RMatrix::zeros((self.levels.len(), self.levels.len()));
        self.collision_rate_matrix_into(temperature_k, partner_densities, &mut rates);
        rates
    }

    /// Fills `rates` with the collisional rate matrix $C_{ij}$ ($\mathrm{s^{-1}}$)
    /// at `temperature_k` ($\mathrm{K}$), reusing the existing allocation when
    /// `rates` already has shape `(n_levels, n_levels)`.
    pub fn collision_rate_matrix_into(
        &self,
        temperature_k: f64,
        partner_densities: &[(&str, f64)],
        rates: &mut RMatrix,
    ) {
        const STACK_LEVELS: usize = 128;

        let n = self.levels.len();
        if rates.dim() == (n, n) {
            rates.fill(0.0);
        } else {
            *rates = RMatrix::zeros((n, n));
        }
        if n == 0 {
            return;
        }
        let inv_t = if temperature_k > 0.0 {
            codata::SECOND_RADIATION_CONSTANT_CGS / temperature_k
        } else {
            f64::INFINITY
        };
        let mut e_min = f64::INFINITY;
        let mut e_max = f64::NEG_INFINITY;
        for level in &self.levels {
            let e = level.energy.as_wavenumber_cm_inv();
            if e < e_min {
                e_min = e;
            }
            if e > e_max {
                e_max = e;
            }
        }
        // Precompute shifted Boltzmann weights g_i * exp(-(E_i - E_min) / T) once per level
        // when the full energy span cannot underflow, avoiding O(N^2) exp() evaluations.
        let use_boltz = inv_t.is_finite() && (e_max - e_min) * inv_t < 650.0;
        let mut boltz_stack = [0.0_f64; STACK_LEVELS];
        let mut boltz_heap: Vec<f64> = Vec::new();
        let boltz: &[f64] = if use_boltz {
            if n <= STACK_LEVELS {
                for (i, level) in self.levels.iter().enumerate() {
                    let de = level.energy.as_wavenumber_cm_inv() - e_min;
                    boltz_stack[i] = level.weight * (-de * inv_t).exp();
                }
                &boltz_stack[..n]
            } else {
                boltz_heap.reserve_exact(n);
                for level in &self.levels {
                    let de = level.energy.as_wavenumber_cm_inv() - e_min;
                    boltz_heap.push(level.weight * (-de * inv_t).exp());
                }
                &boltz_heap
            }
        } else {
            &[]
        };

        for &(name, density) in partner_densities {
            if density == 0.0 {
                continue;
            }
            let Some(partner) = self.partners.iter().find(|p| p.name == name) else {
                continue;
            };
            let (lo, hi, frac) = temperature_bracket(temperature_k, &partner.temperatures_k);
            if use_boltz {
                for ct in &partner.transitions {
                    let k = if lo == hi {
                        ct.coefficients[lo]
                    } else {
                        let k0 = ct.coefficients[lo];
                        k0 + frac * (ct.coefficients[hi] - k0)
                    };
                    let downward = density * k;
                    rates[[ct.upper, ct.lower]] += downward;
                    rates[[ct.lower, ct.upper]] += downward * (boltz[ct.upper] / boltz[ct.lower]);
                }
            } else {
                for ct in &partner.transitions {
                    let k = if lo == hi {
                        ct.coefficients[lo]
                    } else {
                        let k0 = ct.coefficients[lo];
                        k0 + frac * (ct.coefficients[hi] - k0)
                    };
                    let downward = density * k;
                    let gap_k = codata::SECOND_RADIATION_CONSTANT_CGS
                        * (self.levels[ct.upper].energy.as_wavenumber_cm_inv()
                            - self.levels[ct.lower].energy.as_wavenumber_cm_inv());
                    rates[[ct.upper, ct.lower]] += downward;
                    rates[[ct.lower, ct.upper]] += downward
                        * (self.levels[ct.upper].weight / self.levels[ct.lower].weight)
                        * (-gap_k / temperature_k).exp();
                }
            }
        }
    }

    /// Evaluates [`RadiativeCoupling`] entries for all radiative transitions
    /// using `background_intensity(frequency_hz)` in
    /// $\mathrm{erg\,s^{-1}\,cm^{-2}\,Hz^{-1}\,sr^{-1}}$.
    #[must_use]
    pub fn radiative_couplings(
        &self,
        mut background_intensity: impl FnMut(f64) -> f64,
    ) -> Vec<RadiativeCoupling> {
        self.transitions
            .iter()
            .map(|t| RadiativeCoupling {
                upper: t.upper,
                lower: t.lower,
                einstein_a: t.einstein_a,
                photon_occupation: photon_occupation(
                    t.frequency_hz,
                    background_intensity(t.frequency_hz),
                ),
            })
            .collect()
    }

    /// Solves statistical equilibrium in a prescribed background radiation field
    /// `background_intensity(frequency_hz)` ($\mathrm{erg\,s^{-1}\,cm^{-2}\,Hz^{-1}\,sr^{-1}}$).
    ///
    /// # Errors
    /// Propagates [`ExcitationError`] from [`statistical_equilibrium`].
    pub fn statistical_equilibrium(
        &self,
        collisions: &RMatrix,
        background_intensity: impl FnMut(f64) -> f64,
    ) -> Result<RVector, ExcitationError> {
        let couplings = self.radiative_couplings(background_intensity);
        statistical_equilibrium(&self.levels, collisions, &couplings)
    }

    /// Solves local escape-probability statistical equilibrium in a homogeneous
    /// medium with column density `column` ($\mathrm{cm^{-2}}$) and Doppler
    /// width `width`.
    ///
    /// # Errors
    /// Propagates [`ExcitationError`] from [`escape_probability_equilibrium`].
    pub fn escape_probability_equilibrium(
        &self,
        collisions: &RMatrix,
        background_intensity: impl FnMut(f64) -> f64,
        column: f64,
        width: DopplerWidth,
        geometry: EscapeGeometry,
    ) -> Result<EscapeProbabilitySolution, ExcitationError> {
        let couplings = self.radiative_couplings(background_intensity);
        escape_probability_equilibrium(
            &self.levels,
            collisions,
            &couplings,
            column,
            width,
            geometry,
        )
    }

    /// Net radiative cooling rate per molecule in $\mathrm{erg\,s^{-1}}$ for
    /// normalized `populations` in a background radiation field
    /// `background_intensity(frequency_hz)` ($\mathrm{erg\,s^{-1}\,cm^{-2}\,Hz^{-1}\,sr^{-1}}$).
    ///
    /// Supply `trapping = Some((optical_depths, geometry))` for escape-probability
    /// equilibrium, or `None` for optically thin or converged nonlocal radiation
    /// fields. Positive values indicate net radiative cooling of the gas;
    /// negative values indicate net radiative heating.
    ///
    /// # Errors
    /// Propagates [`ExcitationError`] from [`net_radiative_cooling`].
    pub fn net_radiative_cooling(
        &self,
        populations: &[f64],
        background_intensity: impl FnMut(f64) -> f64,
        trapping: Option<(&[f64], EscapeGeometry)>,
    ) -> Result<f64, ExcitationError> {
        let couplings = self.radiative_couplings(background_intensity);
        net_radiative_cooling(&self.levels, &couplings, populations, trapping)
    }

    /// Evaluates line-center emission and net absorption coefficients for one
    /// radiative transition given fractional `populations` and molecular number
    /// density `number_density` ($\mathrm{cm^{-3}}$).
    ///
    /// # Errors
    /// Returns [`SpeciesError::TransitionOutOfRange`] or
    /// [`SpeciesError::PopulationCountMismatch`].
    pub fn line_coefficients(
        &self,
        transition: usize,
        populations: &[f64],
        number_density: f64,
        width: DopplerWidth,
    ) -> Result<LineCoefficients, SpeciesError> {
        let t = self
            .transitions
            .get(transition)
            .ok_or(SpeciesError::TransitionOutOfRange {
                index: transition,
                count: self.transitions.len(),
            })?;
        if populations.len() != self.levels.len() {
            return Err(SpeciesError::PopulationCountMismatch {
                expected: self.levels.len(),
                actual: populations.len(),
            });
        }
        let weight_ratio = self.levels[t.upper].weight / self.levels[t.lower].weight;
        Ok(LineCoefficients::from_populations(
            t.frequency_hz,
            t.einstein_a,
            weight_ratio,
            number_density * populations[t.upper],
            number_density * populations[t.lower],
            width,
        ))
    }

    /// Evaluates homogeneous-slab line observables for one radiative transition
    /// given fractional `populations`, total species column density `column`
    /// ($\mathrm{cm^{-2}}$), Doppler width `width`, and incident specific
    /// intensity `background_intensity` ($\mathrm{erg\,s^{-1}\,cm^{-2}\,Hz^{-1}\,sr^{-1}}$).
    ///
    /// # Errors
    /// Returns [`SpeciesError::TransitionOutOfRange`] or
    /// [`SpeciesError::PopulationCountMismatch`].
    pub fn slab_line_observables(
        &self,
        transition: usize,
        populations: &[f64],
        column: f64,
        width: DopplerWidth,
        background_intensity: f64,
    ) -> Result<LineObservables, SpeciesError> {
        let t = self
            .transitions
            .get(transition)
            .ok_or(SpeciesError::TransitionOutOfRange {
                index: transition,
                count: self.transitions.len(),
            })?;
        if populations.len() != self.levels.len() {
            return Err(SpeciesError::PopulationCountMismatch {
                expected: self.levels.len(),
                actual: populations.len(),
            });
        }
        let weight_ratio = self.levels[t.upper].weight / self.levels[t.lower].weight;
        Ok(slab_line_observables(
            t.frequency_hz,
            t.einstein_a,
            weight_ratio,
            column * populations[t.upper],
            column * populations[t.lower],
            width,
            background_intensity,
        ))
    }
}

#[cfg(test)]
mod tests {
    use spectre::database::lamda::LamdaData;

    use super::FrequencyConvention;
    use super::Species;
    use super::h2_spin_densities_gerlich;
    use crate::excitation::ExcitationMethod;
    use crate::line::DopplerWidth;

    const SAMPLE_LAMDA: &str = "\
!MOLECULE
CO
!MOLECULAR WEIGHT
28.0
!NUMBER OF ENERGY LEVELS
2
!LEVEL + ENERGIES(cm^-1) + WEIGHT + J
1 0.0 1.0 0
2 3.845 3.0 1
!NUMBER OF RADIATIVE TRANSITIONS
1
!TRANS + UP + LOW + EINSTEINA(s^-1) + FREQ(GHz) + E_u(K)
1 2 1 7.203e-8 115.2712 5.53
!NUMBER OF COLL PARTNERS
1
!COLLISIONS BETWEEN
1 H2
!NUMBER OF COLL TRANS
2
!NUMBER OF COLL TEMPS
2
!COLL TEMPS
10.0 100.0
!TRANS + UP + LOW + COLLRATES(cm^3 s^-1)
1 2 1 3.0e-11 4.0e-11
2 1 2 9.9e-10 9.9e-10
";

    #[test]
    fn from_lamda_drops_inverted_collisions_and_exposes_labels_and_einstein_b() {
        let lamda = LamdaData::from_reader(SAMPLE_LAMDA.as_bytes()).unwrap();
        let species = Species::from_lamda(&lamda, FrequencyConvention::Tabulated).unwrap();

        assert_eq!(species.level_labels(), &["0", "1"]);
        assert!(species.has_any_partner(&[("H2", 1e4)]));
        assert!(!species.has_any_partner(&[("H2", 0.0), ("He", 1e4)]));

        // Inverted row (1 -> 2, E_up < E_low) must be dropped rather than amplifying C[1,0].
        let c = species.collision_rate_matrix(10.0, &[("H2", 1.0)]);
        assert!((c[[1, 0]] - 3.0e-11).abs() < 1e-24);

        let b_ul = species.transitions()[0].einstein_b_ul();
        let b_lu = species.einstein_b_lu(0).unwrap();
        assert!((b_lu - 3.0 * b_ul).abs() < 1e-12 * b_lu);
    }

    #[test]
    fn select_excitation_method_tracks_density_and_optical_depth_regimes() {
        let lamda = LamdaData::from_reader(SAMPLE_LAMDA.as_bytes()).unwrap();
        let species = Species::from_lamda(&lamda, FrequencyConvention::Tabulated).unwrap();
        let lte = species.lte_populations(50.0);
        let width = DopplerWidth::from_b(2.0e4).unwrap();

        let c_high = species.collision_rate_matrix(50.0, &[("H2", 1e9)]);
        assert_eq!(
            species.select_excitation_method(&c_high, &lte, 1e-3, 1e10, width, &[0]),
            ExcitationMethod::Lte
        );

        let c_low = species.collision_rate_matrix(50.0, &[("H2", 1e1)]);
        assert_eq!(
            species.select_excitation_method(&c_low, &lte, 1e-8, 1e10, width, &[0]),
            ExcitationMethod::OpticallyThin
        );
        assert_eq!(
            species.select_excitation_method(&c_low, &lte, 1e3, 1e16, width, &[0]),
            ExcitationMethod::EscapeProbability
        );
    }

    #[test]
    fn h2_spin_densities_gerlich_covers_all_temperature_regimes() {
        let cold = h2_spin_densities_gerlich(1.0, 5.0);
        assert!((cold.ortho / cold.para - 1e-3).abs() < 1e-15);
        assert!((cold.ortho + cold.para - 1.0).abs() < 1e-15);

        let low = h2_spin_densities_gerlich(2.0, 20.0);
        let expected_low = 9.35 * (-169.4_f64 / 20.0).exp();
        assert!((low.ortho / low.para - expected_low).abs() < 1e-12);
        assert!((low.ortho + low.para - 2.0).abs() < 1e-15);

        let mid = h2_spin_densities_gerlich(1.0, 200.0);
        assert!((mid.ortho / mid.para - f64::midpoint(2.774, 2.8929)).abs() < 1e-12);

        let hot = h2_spin_densities_gerlich(4.0, 400.0);
        assert!((hot.ortho - 3.0).abs() < 1e-15);
        assert!((hot.para - 1.0).abs() < 1e-15);
    }
}
