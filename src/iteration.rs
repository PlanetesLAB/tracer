//! Iterative radiative transfer and convergence acceleration.

use std::mem;

use anyhow::Result;
use anyhow::bail;

/// Fits one pair of Ng extrapolation coefficients across the supplied components.
/// For each component, supply four successive values $x_0, x_1, x_2, x_3$
/// from newest to oldest and its least-squares weight. Unit weights give an
/// unweighted fit. For scattering emissivity, use $1/J_\nu$ for inverse
/// mean-intensity weighting. Supply one frequency at a time to fit each
/// frequency separately.
///
/// The returned coefficients $a$ and $b$ give the extrapolated value
/// $(1-a-b)x_0 + ax_1 + bx_2$ for each component. A rank-deficient fit returns
/// `None`.
/// See [Olson et al. (1986), Section 5](https://scixplorer.org/abs/1986JQSRT..35..431O).
pub fn ng_coefficients(samples: impl IntoIterator<Item = ([f64; 4], f64)>) -> Option<[f64; 2]> {
    let mut d1_squared = 0.0;
    let mut d2_squared = 0.0;
    let mut d1_d2 = 0.0;
    let mut d0_d1 = 0.0;
    let mut d0_d2 = 0.0;
    for ([x0, x1, x2, x3], weight) in samples {
        let d0 = x0 - x1;
        let d1 = d0 - (x1 - x2);
        let d2 = d0 - (x2 - x3);
        d1_squared += d1 * d1 * weight;
        d2_squared += d2 * d2 * weight;
        d1_d2 += d1 * d2 * weight;
        d0_d1 += d0 * d1 * weight;
        d0_d2 += d0 * d2 * weight;
    }
    let diagonal_product = d1_squared * d2_squared;
    let determinant = diagonal_product - d1_d2 * d1_d2;
    if determinant <= f64::EPSILON * diagonal_product {
        return None;
    }
    let a = (d0_d1 * d2_squared - d0_d2 * d1_d2) / determinant;
    let b = (d1_squared * d0_d2 - d1_d2 * d0_d1) / determinant;
    Some([a, b])
}

/// Sums the emissivity from successive orders of scattering.
/// Supply `first_order` as the emissivity from photons scattered once. The
/// callback transports only the previous order and writes the next scattered
/// emissivity into a zeroed buffer in the same cell and frequency order.
/// Emissivities are in $\mathrm{erg\,s^{-1}\,cm^{-3}\,Hz^{-1}\,sr^{-1}}$.
///
/// Stop when the latest order is at most `relative_tolerance` times the
/// accumulated emissivity in every component. The limit `max_orders` includes
/// the first order. For the scattering-order expansion, see
/// [Baes & Dejonghe (2001)](https://scixplorer.org/abs/2001MNRAS.326..722B).
///
/// # Errors
/// Propagates callback errors and returns an error if the sum fails to meet
/// the stopping criterion within `max_orders`.
pub fn scattering_orders(
    first_order: Vec<f64>,
    mut scatter: impl FnMut(&[f64], &mut [f64]) -> Result<()>,
    relative_tolerance: f64,
    max_orders: usize,
) -> Result<Vec<f64>> {
    let mut latest = first_order;
    let mut total = vec![0.0; latest.len()];
    let mut next = vec![0.0; latest.len()];
    for order in 1..=max_orders {
        let mut converged = true;
        for (sum, &emissivity) in total.iter_mut().zip(&latest) {
            *sum += emissivity;
            converged &= emissivity <= relative_tolerance * *sum;
        }
        if converged {
            return Ok(total);
        }
        if order < max_orders {
            next.fill(0.0);
            scatter(&latest, &mut next)?;
            mem::swap(&mut latest, &mut next);
        }
    }
    bail!("scattering did not converge in {max_orders} orders")
}
