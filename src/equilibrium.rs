//! Statistical equilibrium in prescribed and iterated radiation fields.

use std::collections::VecDeque;
use std::num::NonZeroUsize;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use anyhow::ensure;
use codata::aliases::{C_CGS, H_CGS};
use ndarray_linalg::{FactorizeInto, Solve};
use planetes_ext::types::{RMatrix, RVector};
use spectre::database::Level;

/// Radiative transition with photon occupation at its line frequency.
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

/// Radiative transition for diagonal Lambda acceleration of an isolated line.
#[derive(Clone, Copy, Debug)]
pub struct DiagonalLambdaTransition {
    pub upper: usize,
    pub lower: usize,
    /// Spontaneous emission rate in $\mathrm{s^{-1}}$.
    pub einstein_a: f64,
    /// Complement of the local Lambda diagonal, $1-\Lambda^*$.
    pub escape_fraction: f64,
    /// Photon occupation from the formal solution after subtracting the
    /// local diagonal contribution of the previous population field.
    pub nonlocal_photon_occupation: f64,
}

/// Converged populations from Lambda iteration.
pub struct LambdaEquilibrium {
    /// Fractional populations in input cell and level order.
    pub populations: Vec<RVector>,
    /// Number of complete transport and population updates.
    pub iterations: usize,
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
    solve_with_rates(levels, collisions, lines.iter().copied().map(Into::into))
}

/// Solves nonlocal statistical equilibrium by Lambda iteration.
/// Supply one collision matrix and one vector of initial population fractions
/// per cell, using the shared level order. The transport callback receives the
/// previous population field and returns transitions in the same cell order.
///
/// Return [`RadiativeTransition`] for ordinary iteration or
/// [`DiagonalLambdaTransition`] for accelerated iteration with isolated lines.
/// Evaluate the diagonal at the previous opacity.
///
/// After each transport pass, all cells are updated at fixed radiation rates.
/// Convergence requires the largest absolute change in population fraction to
/// be at most `tolerance`.
///
/// # Ng acceleration
///
/// Ng extrapolates the populations toward their fixed point using four
/// consecutive solves. A least-squares fit over all cells and levels chooses
/// one pair of coefficients to minimize the estimated change between iterates.
/// Those coefficients combine the three most recent population fields.
/// See [Ng (1974)](https://scixplorer.org/abs/1974JChPh..61.2680N) for the original
/// method and [Olson et al. (1986), Section 5](https://scixplorer.org/abs/1986JQSRT..35..431O)
/// for the line-transfer formulation.
///
/// Set `ng_interval` to `Some(n)` to attempt extrapolation at multiples of `n`
/// completed updates when four solved fields are available. `None` disables
/// it. If the fit is rank-deficient or yields invalid fractions, the solver
/// continues from the latest solved field. An accepted extrapolation starts a
/// fresh history and supplies the populations for the next transport pass.
/// The solver tests convergence after the subsequent population update.
///
/// # Errors
///
/// Returns an error when the cell counts differ or `max_iterations` is reached.
/// Propagates transport and equilibrium errors.
pub fn lambda_iteration<T: Into<RadiativeRates>>(
    levels: &[Level],
    collisions: &[RMatrix],
    mut populations: Vec<RVector>,
    mut transport: impl FnMut(&[RVector]) -> Result<Vec<Vec<T>>>,
    tolerance: f64,
    max_iterations: usize,
    ng_interval: Option<NonZeroUsize>,
) -> Result<LambdaEquilibrium> {
    let mut history: VecDeque<Vec<RVector>> = VecDeque::new();
    for iterations in 1..=max_iterations {
        let radiation = transport(&populations)?;
        ensure!(
            radiation.len() == populations.len() && collisions.len() == populations.len(),
            "expected one population vector, collision matrix, and transition list per cell"
        );
        let next = collisions
            .iter()
            .zip(radiation)
            .enumerate()
            .map(|(cell, (rates, lines))| {
                solve_with_rates(levels, rates, lines.into_iter().map(Into::into))
                    .with_context(|| format!("solving level populations in cell {cell}"))
            })
            .collect::<Result<Vec<_>>>()?;
        let converged = populations.iter().zip(&next).all(|(old, new)| {
            old.len() == new.len()
                && old
                    .iter()
                    .zip(new)
                    .all(|(old, new)| (new - old).abs() <= tolerance)
        });
        if converged {
            return Ok(LambdaEquilibrium {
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
    bail!("Lambda iteration did not converge in {max_iterations} updates")
}

fn ng_extrapolate([current, previous, older, oldest]: [&[RVector]; 4]) -> Option<Vec<RVector>> {
    let mut d1_squared = 0.0;
    let mut d2_squared = 0.0;
    let mut d1_d2 = 0.0;
    let mut d0_d1 = 0.0;
    let mut d0_d2 = 0.0;
    for (((x0, x1), x2), x3) in current
        .iter()
        .flatten()
        .zip(previous.iter().flatten())
        .zip(older.iter().flatten())
        .zip(oldest.iter().flatten())
    {
        let d0 = x0 - x1;
        let d1 = d0 - (x1 - x2);
        let d2 = d0 - (x2 - x3);
        d1_squared += d1 * d1;
        d2_squared += d2 * d2;
        d1_d2 += d1 * d2;
        d0_d1 += d0 * d1;
        d0_d2 += d0 * d2;
    }
    let diagonal_product = d1_squared * d2_squared;
    let determinant = diagonal_product - d1_d2 * d1_d2;
    if determinant <= f64::EPSILON * diagonal_product {
        return None;
    }
    let a = (d0_d1 * d2_squared - d0_d2 * d1_d2) / determinant;
    let b = (d1_squared * d0_d2 - d1_d2 * d0_d1) / determinant;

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

/// Radiative rate contributions from an ordinary or diagonal Lambda transition.
pub struct RadiativeRates {
    upper: usize,
    lower: usize,
    downward: f64,
    stimulated: f64,
}

impl From<RadiativeTransition> for RadiativeRates {
    fn from(line: RadiativeTransition) -> Self {
        Self {
            upper: line.upper,
            lower: line.lower,
            downward: line.einstein_a * (1.0 + line.photon_occupation),
            stimulated: line.einstein_a * line.photon_occupation,
        }
    }
}

impl From<DiagonalLambdaTransition> for RadiativeRates {
    fn from(line: DiagonalLambdaTransition) -> Self {
        Self {
            upper: line.upper,
            lower: line.lower,
            downward: line.einstein_a * (line.escape_fraction + line.nonlocal_photon_occupation),
            stimulated: line.einstein_a * line.nonlocal_photon_occupation,
        }
    }
}

fn solve_with_rates(
    levels: &[Level],
    collisions: &RMatrix,
    lines: impl Iterator<Item = RadiativeRates>,
) -> Result<RVector> {
    let n = levels.len();
    ensure!(
        n > 0 && collisions.dim() == (n, n),
        "collision matrix does not match a nonempty level list"
    );
    let mut rates = collisions.clone();
    for line in lines {
        let (u, l) = (line.upper, line.lower);
        ensure!(u < n && l < n && u != l, "invalid transition {u} -> {l}");
        rates[[u, l]] += line.downward;
        rates[[l, u]] += line.stimulated * (levels[u].weight / levels[l].weight);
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
