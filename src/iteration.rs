//! Acceleration of fixed-point iterations.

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
