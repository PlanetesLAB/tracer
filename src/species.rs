//! Prepared radiative species, collision partners, and collisional rate matrices.

use codata::aliases::C_CGS;
use planetes_ext::interp::linear;
use planetes_ext::physics::photon_occupation;
use planetes_ext::types::{RMatrix, RVector};
use spectre::database::Level;
use spectre::database::lamda::LamdaData;
use thiserror::Error;

use crate::excitation::{EscapeGeometry, ExcitationError};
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
    transitions: Vec<Transition>,
    partners: Vec<OwnedCollisionPartner>,
}

impl Species {
    /// Prepares a radiative species from a parsed LAMDA datafile.
    ///
    /// Maps 1-based LAMDA level identifiers onto zero-based indices and validates
    /// all radiative and collisional references once.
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

    /// Radiative transitions in catalogue order.
    #[must_use]
    pub fn transitions(&self) -> &[Transition] {
        &self.transitions
    }

    /// Names of collision partners present in the species' rate tables.
    pub fn partner_names(&self) -> impl Iterator<Item = &str> {
        self.partners.iter().map(|partner| partner.name.as_str())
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
        for &(name, density) in partner_densities {
            if density == 0.0 {
                continue;
            }
            let Some(partner) = self.partners.iter().find(|p| p.name == name) else {
                continue;
            };
            for ct in &partner.transitions {
                accumulate_collision_pair(
                    &mut rates,
                    &self.levels,
                    temperature_k,
                    density,
                    &partner.temperatures_k,
                    ct.upper,
                    ct.lower,
                    &ct.coefficients,
                );
            }
        }
        rates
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
