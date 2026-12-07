//! Statistical equilibrium in prescribed and iterated radiation fields.

use std::collections::VecDeque;
use std::num::NonZeroUsize;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use anyhow::ensure;
use codata::aliases::{C_CGS, H_CGS};
use ndarray::Axis;
use ndarray::linalg::general_mat_mul;
use ndarray::s;
use planetes_ext::types::{RMatrix, RVector};
use spectre::database::Level;

use crate::iteration::ng_coefficients;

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
    /// ratio $C_{ul}/A_{ul}$ and estimated line-centre optical depth $\tau$.
    ///
    /// Selects LTE when $(C_{ul}/A_{ul})\max(1,\tau)\ge100$, optically thin
    /// statistical equilibrium when $\tau\le0.01$, and escape-probability
    /// trapping otherwise. Callers may construct any variant explicitly.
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
    Ordinary { ng_interval: Option<NonZeroUsize> },
    /// Diagonal accelerated Lambda iteration with optional Ng acceleration interval.
    DiagonalAli { ng_interval: Option<NonZeroUsize> },
}

impl IterationMethod {
    /// Recommends an iteration scheme from the total line optical depth $\tau$
    /// and collisional thermalization parameter $\epsilon=C_{ul}/(A_{ul}+C_{ul})$.
    ///
    /// Selects ordinary Lambda iteration with 4-step Ng acceleration for
    /// $\tau<1$, diagonal ALI with 8-step Ng acceleration for moderate-to-high
    /// optical depth, and monotonic diagonal ALI without Ng in the extreme
    /// scattering regime ($\tau\ge500$ and $\epsilon\le10^{-3}$). Callers may
    /// construct any variant explicitly.
    #[must_use]
    pub fn select(optical_depth: f64, thermalization: f64) -> Self {
        let tau = optical_depth.abs();
        if tau < 1.0 {
            Self::Ordinary {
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
            Self::Ordinary { ng_interval } | Self::DiagonalAli { ng_interval } => ng_interval,
        }
    }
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
    let samples = current
        .iter()
        .flatten()
        .zip(previous.iter().flatten())
        .zip(older.iter().flatten())
        .zip(oldest.iter().flatten())
        .map(|(((&x0, &x1), &x2), &x3)| ([x0, x1, x2, x3], 1.0));
    let [a, b] = ng_coefficients(samples)?;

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
        ensure!(u < n && l < n, "invalid transition {u} -> {l}");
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

const GTH_BLOCK_SIZE: usize = 24;
const GTH_DENSE_THRESHOLD: usize = 32;

fn closed_class(rates: &RMatrix) -> Result<Vec<(usize, f64, f64)>> {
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
    let mut closed: Vec<(usize, f64, f64)> = visited
        .iter()
        .enumerate()
        .filter(|&(_, &in_class)| in_class)
        .map(|(i, _)| {
            let row = rates.row(i);
            let row_max = row.iter().copied().fold(0.0_f64, f64::max);
            let scaled_sum = if row_max > 0.0 {
                row.iter().map(|&rate| rate / row_max).sum()
            } else {
                0.0
            };
            (i, row_max, scaled_sum)
        })
        .collect();
    // Place states with smaller total outgoing rates first so high-energy
    // states with fast downward transitions are eliminated first.
    closed.sort_by(|a, b| (a.1.ln() + a.2.ln()).total_cmp(&(b.1.ln() + b.2.ln())));
    Ok(closed)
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

fn eliminate_panel(matrix: &mut [f64], dim: usize, start: usize, end: usize) -> Result<usize> {
    let mut nnz_panel = 0_usize;
    for k in (start.max(1)..end).rev() {
        let row_k_start = k * dim;
        let outgoing: f64 = matrix[row_k_start..row_k_start + k].iter().sum();
        ensure!(
            outgoing > 0.0 && outgoing.is_finite(),
            "unresolved equilibrium populations"
        );
        let (head, tail) = matrix.split_at_mut(row_k_start);
        let row_k = &tail[..k];
        for i in start..k {
            let row_i = &mut head[i * dim..(i + 1) * dim];
            let incoming = row_i[k];
            if incoming > 0.0 {
                let weight = incoming / outgoing;
                ensure!(weight.is_finite(), "unresolved equilibrium populations");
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
                ensure!(weight.is_finite(), "unresolved equilibrium populations");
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
) -> Result<()> {
    if start >= GTH_DENSE_THRESHOLD && nnz_panel * 4 >= start * panel_width {
        let (mut top, bottom) = matrix.view_mut().split_at(Axis(0), start);
        let (mut leading, right) = top.view_mut().split_at(Axis(1), start);
        let left = right.slice(s![.., ..panel_width]);
        let bottom_panel = bottom.slice(s![..panel_width, ..start]);
        general_mat_mul(1.0, &left, &bottom_panel, 1.0, &mut leading);
        return Ok(());
    }
    let dim = matrix.ncols();
    let slice = matrix.as_slice_mut().context("noncontiguous rate matrix")?;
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

fn back_substitute(matrix: &[f64], dim: usize) -> Result<Vec<f64>> {
    let mut pop = vec![0.0_f64; dim];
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
    ensure!(
        pop.iter().all(|&value| value.is_finite() && value >= 0.0) && peak > 0.0,
        "unresolved equilibrium populations"
    );
    let mut total = 0.0_f64;
    for value in &mut pop {
        *value /= peak;
        total += *value;
    }
    ensure!(
        total.is_finite() && total > 0.0,
        "unresolved equilibrium populations"
    );
    for value in &mut pop {
        *value /= total;
    }
    Ok(pop)
}

// Subtraction-free Grassmann-Taksar-Heyman elimination on the embedded jump
// chain of the closed class preserves entrywise relative accuracy, avoids
// intermediate overflow at extreme rate scales, and guarantees nonnegativity.
fn stationary_populations(rates: &RMatrix) -> Result<RVector> {
    let n = rates.nrows();
    let closed = closed_class(rates)?;
    let dim = closed.len();
    let mut population = RVector::zeros(n);
    if dim == 1 {
        population[closed[0].0] = 1.0;
        return Ok(population);
    }

    let mut jump = RMatrix::zeros((dim, dim));
    {
        let slice = jump.as_slice_mut().context("noncontiguous rate matrix")?;
        for (row, &(i, row_max, scaled_sum)) in closed.iter().enumerate() {
            ensure!(
                row_max > 0.0 && scaled_sum > 0.0 && scaled_sum.is_finite(),
                "unresolved equilibrium populations"
            );
            let dst = &mut slice[row * dim..(row + 1) * dim];
            for (col, &(j, _, _)) in closed.iter().enumerate() {
                dst[col] = (rates[[i, j]] / row_max) / scaled_sum;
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
            let slice = jump.as_slice_mut().context("noncontiguous rate matrix")?;
            eliminate_panel(slice, dim, start, end)?
        };
        if start > 0 && nnz_panel > 0 {
            update_leading_block(&mut jump, start, end - start, nnz_panel)?;
        }
        end = start;
    }

    let slice = jump.as_slice().context("noncontiguous rate matrix")?;
    let jump_pop = back_substitute(slice, dim)?;

    // Convert embedded jump-chain weights back to continuous-time populations
    // via pi_i proportional to jump_pop_i / (row_max_i * scaled_sum_i).
    let mut ratios = Vec::with_capacity(dim);
    let mut max_exp = i32::MIN;
    for (&weight, &(_, row_max, scaled_sum)) in jump_pop.iter().zip(&closed) {
        let scaled_weight = weight / scaled_sum;
        if scaled_weight == 0.0 {
            ratios.push((0.0, 0));
            continue;
        }
        let (wm, we) = split_pow2(scaled_weight);
        let (mm, me) = split_pow2(row_max);
        let ratio = wm / mm;
        let exp = we - me;
        max_exp = max_exp.max(exp);
        ratios.push((ratio, exp));
    }
    ensure!(max_exp > i32::MIN, "unresolved equilibrium populations");

    let mut total = 0.0_f64;
    let mut unnormalized = Vec::with_capacity(dim);
    for &(mantissa, exp) in &ratios {
        let value = if mantissa == 0.0 {
            0.0
        } else {
            scale_pow2(mantissa, exp - max_exp)
        };
        total += value;
        unnormalized.push(value);
    }
    ensure!(
        total.is_finite() && total > 0.0,
        "unresolved equilibrium populations"
    );
    for (&(i, _, _), &value) in closed.iter().zip(&unnormalized) {
        population[i] = value / total;
    }
    Ok(population)
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use planetes_ext::types::RMatrix;

    use super::stationary_populations;
    use super::{ExcitationMethod, IterationMethod};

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
            IterationMethod::Ordinary {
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
        // Store levels in reverse energy order so index 0 is the highest-energy state.
        let energy = |idx: usize| 50.0 * f64::from(u32::try_from(n - 1 - idx).unwrap());
        for i in 0..n {
            for j in (i + 1)..n {
                let de = energy(i) - energy(j);
                let down = 1e-3 / f64::from(u32::try_from(j - i).unwrap()).powi(2);
                rates[[i, j]] = down;
                rates[[j, i]] = down * (-de / temperature).exp();
            }
        }
        let solved = stationary_populations(&rates).unwrap();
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
        let solved = stationary_populations(&rates).unwrap();
        assert_eq!(solved[0], 0.0);
        assert!((solved[1] - 0.75).abs() < 1e-15);
        assert!((solved[2] - 0.25).abs() < 1e-15);

        let disconnected = RMatrix::zeros((2, 2));
        assert!(stationary_populations(&disconnected).is_err());
    }
}
