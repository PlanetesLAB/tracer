//! Inelastic collision rates for molecular excitation.

use anyhow::Result;
use anyhow::ensure;
use planetes_ext::interp::linear;
use planetes_ext::types::RMatrix;
use spectre::database::Level;

/// Downward rate coefficients ($\mathrm{cm^{3}\,s^{-1}}$) on the collider's temperature grid.
pub struct DownwardTransition<'a> {
    pub upper: usize,
    pub lower: usize,
    pub coefficients: &'a [f64],
}

/// One collision partner's number density ($\mathrm{cm^{-3}}$) and rate data.
/// Supply each downward transition once per partner.
pub struct Collider<'a> {
    pub density: f64,
    pub temperatures_k: &'a [f64],
    pub transitions: &'a [DownwardTransition<'a>],
}

/// Approximate thermal $\mathrm{H_2}$ densities (para, ortho), in the units of the total.
/// Use these for spin-resolved collision tables when only total $\mathrm{H_2}$ density is known.
/// The energy gap between $J=1$ and $J=0$ is $\Delta E/k_\mathrm{B}=170.6\,\mathrm{K}$.
/// Their statistical weights are $9$ and $1$,
/// including nuclear spin. The high-temperature ortho/para limit is $3$.
/// See <https://doi.org/10.1016/j.crhy.2005.03.002>.
#[must_use]
pub fn thermal_h2_densities(total: f64, temperature_k: f64) -> (f64, f64) {
    let ratio = (9.0 * (-170.6 / temperature_k).exp()).min(3.0);
    let para = total / (1.0 + ratio);
    (para, para * ratio)
}

/// Builds the collision matrix in $\mathrm{s^{-1}}$, indexed by `[initial_level, final_level]`.
/// Its diagonal is zero. A row sum gives the inverse collisional lifetime.
/// Downward coefficients interpolate linearly in temperature and hold their
/// endpoint values outside the grid. Upward rates follow detailed balance.
///
/// # Errors
/// Requires a nonempty grid for each collider, in-range level indices, and one
/// coefficient per temperature for each transition.
pub fn collision_rates(
    levels: &[Level],
    temperature_k: f64,
    colliders: &[Collider<'_>],
) -> Result<RMatrix> {
    let mut rates = RMatrix::zeros((levels.len(), levels.len()));
    for collider in colliders {
        let grid = collider.temperatures_k;
        for transition in collider.transitions {
            let (u, l) = (transition.upper, transition.lower);
            let k = transition.coefficients;
            ensure!(
                u < levels.len() && l < levels.len() && !grid.is_empty() && k.len() == grid.len(),
                "invalid level indices or coefficient table for transition {u} -> {l}"
            );
            let downward = collider.density * linear(temperature_k, grid, k);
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
