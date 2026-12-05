//! Optically thin statistical equilibrium in a prescribed radiation field.

use anyhow::Context;
use anyhow::Result;
use anyhow::ensure;
use codata::aliases::{C_CGS, H_CGS};
use ndarray_linalg::{FactorizeInto, Solve};
use planetes_ext::types::{RMatrix, RVector};
use spectre::database::Level;

/// Radiative transition with a prescribed background at its line frequency.
#[derive(Clone, Copy, Debug)]
pub struct RadiativeTransition {
    pub upper: usize,
    pub lower: usize,
    /// Spontaneous emission rate in $\mathrm{s^{-1}}$.
    pub einstein_a: f64,
    /// Dimensionless photon occupation $c^2 J_\nu/(2h\nu^3)$.
    /// Set to zero for spontaneous emission into vacuum.
    pub photon_occupation: f64,
}

/// Converts mean specific intensity $J_\nu$ to photon occupation $c^2 J_\nu/(2h\nu^3)$.
/// Supply frequency in Hz and intensity in
/// $\mathrm{erg\,s^{-1}\,cm^{-2}\,Hz^{-1}\,sr^{-1}}$.
#[must_use]
pub fn photon_occupation(frequency_hz: f64, mean_intensity: f64) -> f64 {
    let conversion = C_CGS * C_CGS / (2.0 * H_CGS);
    (mean_intensity.ln() + conversion.ln() - 3.0 * frequency_hz.ln()).exp()
}

/// Solves for normalized level populations at fixed collision and radiation rates.
/// Supply the collision matrix in $\mathrm{s^{-1}}$, indexed by initial and
/// final level with zero diagonal. Returned fractions follow input level order.
///
/// # Errors
///
/// Requires a nonempty set of levels, a matching collision matrix, and in-range
/// transition indices. Returns an error for invalid total rates, an undetermined
/// steady state, or linear solve failure.
pub fn optically_thin_populations(
    levels: &[Level],
    collisions: &RMatrix,
    lines: &[RadiativeTransition],
) -> Result<RVector> {
    let n = levels.len();
    ensure!(
        n > 0 && collisions.dim() == (n, n),
        "collision matrix does not match a nonempty level list"
    );
    for line in lines {
        let (u, l) = (line.upper, line.lower);
        ensure!(u < n && l < n && u != l, "invalid transition {u} -> {l}");
    }
    solve_populations(levels, collisions, lines)
}

pub(crate) fn solve_populations(
    levels: &[Level],
    collisions: &RMatrix,
    lines: &[RadiativeTransition],
) -> Result<RVector> {
    let mut rates = collisions.clone();
    for line in lines {
        let (u, l) = (line.upper, line.lower);
        let downward = rates[[u, l]] + line.einstein_a * (1.0 + line.photon_occupation);
        let upward = rates[[l, u]]
            + line.einstein_a * line.photon_occupation * (levels[u].weight / levels[l].weight);
        rates[[u, l]] = downward;
        rates[[l, u]] = upward;
    }
    // Self-rates never enter the population balance.
    rates.diag_mut().fill(0.0);
    ensure!(
        rates.iter().all(|&rate| rate.is_finite() && rate >= 0.0),
        "invalid total transition rate"
    );
    stationary_populations(&rates)
}

// Follow directed transitions. In reverse, this marks levels that can feed the seed.
fn mark_reachable(rates: &RMatrix, seed: usize, reverse: bool, visited: &mut [bool]) {
    let mut pending = vec![seed];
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

fn stationary_populations(rates: &RMatrix) -> Result<RVector> {
    let n = rates.nrows();
    let mut visited = vec![false; n];
    let mut anchor = 0;
    // The last reverse-search root belongs to the unique closed class if one exists.
    for i in 0..n {
        if !visited[i] {
            anchor = i;
            mark_reachable(rates, i, true, &mut visited);
        }
    }
    visited.fill(false);
    mark_reachable(rates, anchor, true, &mut visited);
    ensure!(
        visited.iter().all(|&v| v),
        "multiple closed sets of levels; their relative populations are undetermined"
    );
    visited.fill(false);
    mark_reachable(rates, anchor, false, &mut visited);
    let active: Vec<_> = (0..n).filter(|&i| visited[i] && i != anchor).collect();
    let mut population = RVector::zeros(n);
    population[anchor] = 1.0;
    if active.is_empty() {
        return Ok(population);
    }

    // Solve inflow = outflow relative to the anchor population. Transient
    // levels have exactly zero population and never enter the factorization.
    let m = active.len();
    let mut balance = RMatrix::zeros((m, m));
    let mut inflow = RVector::zeros(m);
    for (row, &i) in active.iter().enumerate() {
        let loss = rates.row(i).sum();
        for (col, &j) in active.iter().enumerate() {
            balance[(row, col)] = if i == j { loss } else { -rates[[j, i]] };
        }
        inflow[row] = rates[[anchor, i]];
        let scale = balance
            .row(row)
            .fold(inflow[row], |peak, x| peak.max(x.abs()));
        balance.row_mut(row).mapv_inplace(|v| v / scale);
        inflow[row] /= scale;
    }
    ensure!(
        balance
            .iter()
            .chain(inflow.iter())
            .all(|value| value.is_finite()),
        "unrepresentable level balance"
    );
    let relative = balance
        .factorize_into()
        .context("level balance factorization failed")?
        .solve_into(inflow)
        .context("level balance solve failed")?;
    ensure!(
        relative
            .iter()
            .all(|&value| value.is_finite() && value >= 0.0),
        "unresolved equilibrium populations"
    );
    for (&i, &value) in active.iter().zip(relative.iter()) {
        population[i] = value;
    }
    let peak = relative.iter().copied().fold(1.0, f64::max);
    population /= peak;
    let total = population.sum();
    Ok(population / total)
}
