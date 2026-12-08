//! Collision partners, spin-isomer densities, and collisional rate matrices.

use planetes_ext::interp::linear;
use planetes_ext::types::RMatrix;
use spectre::database::Level;
use thiserror::Error;

/// Errors returned when building collisional rate matrices.
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum SpeciesError {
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
            let downward = partner.density * linear(temperature_k, grid, k);
            let gap_k = codata::SECOND_RADIATION_CONSTANT_CGS
                * (levels[u].energy.as_wavenumber_cm_inv()
                    - levels[l].energy.as_wavenumber_cm_inv());
            rates[[u, l]] += downward;
            rates[[l, u]] +=
                downward * (levels[u].weight / levels[l].weight) * (-gap_k / temperature_k).exp();
        }
    }
    Ok(rates)
}
