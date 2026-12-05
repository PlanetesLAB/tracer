//! Monochromatic radiative transfer along a ray.

use anyhow::Result;
use anyhow::ensure;

use crate::line::LineCoefficients;

/// Interpolation of the incident specific intensity at an upstream crossing.
pub struct UpwindInterpolation {
    fractions: [f64; 3],
}

impl UpwindInterpolation {
    /// Prepares linear interpolation in position along the crossing surface,
    /// local direction cosine, and local azimuth, in that order.
    /// Each fraction runs from the first sample to the second on its axis.
    ///
    /// # Errors
    ///
    /// Requires all fractions in $[0,1]$.
    pub fn linear(fractions: [f64; 3]) -> Result<Self> {
        ensure!(
            fractions
                .iter()
                .all(|fraction| (0.0..=1.0).contains(fraction)),
            "invalid upstream interpolation fraction"
        );
        Ok(Self { fractions })
    }

    /// Interpolates the eight samples indexed by position, direction cosine,
    /// and azimuth. The result retains the input intensity units.
    ///
    /// # Errors
    ///
    /// Requires finite nonnegative intensities.
    pub fn intensity(&self, samples: [[[f64; 2]; 2]; 2]) -> Result<f64> {
        ensure!(
            samples
                .iter()
                .flatten()
                .flatten()
                .all(|&value| value.is_finite() && value >= 0.0),
            "invalid upstream intensity"
        );
        let [position, direction_cosine, azimuth] = self.fractions;
        let interpolate = |[first, second]: [f64; 2], fraction: f64| {
            if fraction <= 0.5 {
                fraction.mul_add(second - first, first)
            } else {
                (1.0 - fraction).mul_add(first - second, second)
            }
        };
        let along_surface = samples.map(|directions| {
            let azimuth_samples = directions.map(|pair| interpolate(pair, azimuth));
            interpolate(azimuth_samples, direction_cosine)
        });
        Ok(interpolate(along_surface, position))
    }
}

/// Mean transmission from uniformly distributed emission sites to the exit.
pub(crate) fn mean_transmission(tau: f64) -> f64 {
    if tau == 0.0 {
        1.0
    } else {
        -(-tau).exp_m1() / tau
    }
}

pub(crate) fn transmitted_intensity(incident: f64, tau: f64) -> f64 {
    if incident == 0.0 {
        0.0
    } else if tau.abs() > 700.0 {
        // The transmission factor alone may overflow or underflow.
        (incident.ln() - tau).exp()
    } else {
        incident * (-tau).exp()
    }
}

/// Advances specific intensity through one segment with constant coefficients.
/// Apply segments in propagation order, starting at the incident boundary.
/// Supply emissivity $j_\nu$ in $\mathrm{erg\,s^{-1}\,cm^{-3}\,Hz^{-1}\,sr^{-1}}$, signed net
/// absorption $\alpha_\nu$ in $\mathrm{cm^{-1}}$, and length in cm.
/// Incident and returned intensities are in $\mathrm{erg\,s^{-1}\,cm^{-2}\,Hz^{-1}\,sr^{-1}}$.
///
/// At zero opacity the intensity increases by $j_\nu L$. Negative opacity
/// gives unsaturated exponential amplification.
///
/// # Errors
///
/// Requires finite inputs, nonnegative incident intensity, emissivity and
/// length, and representable outgoing intensity.
pub fn constant_segment(
    incident: f64,
    emissivity: f64,
    absorption: f64,
    length: f64,
) -> Result<f64> {
    ensure!(
        absorption.is_finite()
            && [incident, emissivity, length]
                .iter()
                .all(|v| v.is_finite() && *v >= 0.0),
        "invalid constant-segment input"
    );
    if length == 0.0 || (incident == 0.0 && emissivity == 0.0) {
        return Ok(incident);
    }

    let tau = absorption * length;
    let transmitted = transmitted_intensity(incident, tau);
    let emitted = if emissivity == 0.0 {
        0.0
    } else if tau < -700.0 {
        (emissivity.ln() - (-absorption).ln() - tau).exp()
    } else if tau > 1.0 {
        // In a thick cell j L may overflow even for a finite source function.
        let source = emissivity / absorption;
        let absorbed = -(-tau).exp_m1();
        if source.is_finite() {
            source * absorbed
        } else {
            (emissivity * absorbed) / absorption
        }
    } else {
        let unattenuated = emissivity * length;
        let mean = mean_transmission(tau);
        if unattenuated.is_normal() {
            unattenuated * mean
        } else {
            // Form the product in log space if j L alone lost its range.
            (emissivity.ln() + length.ln() + mean.ln()).exp()
        }
    };
    let outgoing = transmitted + emitted;
    ensure!(outgoing.is_finite(), "unrepresentable outgoing intensity");
    Ok(outgoing)
}

/// Treatment of the interpolated emission in a formal transfer step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmissionLimit {
    /// Bound emission using the unattenuated emissivity on the traversed interval.
    Unattenuated,
    /// Use the interpolated source-function integral directly.
    Unbounded,
}

/// Advances intensity from the entrance to the exit of a segment using the
/// endpoint coefficients. Units follow [`constant_segment`]. The optical
/// depth is the trapezoidal integral of absorption. The source function
/// varies linearly with optical depth. When only one endpoint has positive
/// opacity, its source function supplies both endpoints.
/// The unattenuated bound uses the trapezoidal integral of emissivity.
///
/// For $\tau\le10^{-9}$ the emission is the trapezoidal emissivity integral.
/// For $\tau\le10^{-6}$ the incident transmission is $1-\tau$. This branch
/// approximates weak inversions and gives only first-order gain at large
/// negative depth. [`constant_segment`] gives exponential gain in a uniform cell.
///
/// # Errors
///
/// Requires finite inputs, nonnegative emissivities, incident intensity and
/// length, and representable optical depth and outgoing intensity.
pub fn two_endpoint_segment(
    incident: f64,
    entrance: &LineCoefficients,
    exit: &LineCoefficients,
    length: f64,
    limit: EmissionLimit,
) -> Result<f64> {
    ensure!(
        [incident, entrance.emissivity, exit.emissivity, length]
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0)
            && entrance.absorption.is_finite()
            && exit.absorption.is_finite(),
        "invalid two-endpoint segment input"
    );
    if length == 0.0 {
        return Ok(incident);
    }
    let tau = entrance.absorption.midpoint(exit.absorption) * length;
    ensure!(tau.is_finite(), "unrepresentable segment optical depth");
    let unattenuated = entrance.emissivity.midpoint(exit.emissivity) * length;
    let transmission = if tau <= 1e-6 { 1.0 - tau } else { (-tau).exp() };
    let emitted = if tau <= 1e-9 {
        unattenuated
    } else {
        let (upstream, downstream) = if tau <= 1e-6 {
            (0.5 * tau, 0.5 * tau)
        } else {
            let mean = mean_transmission(tau);
            (mean - transmission, 1.0 - mean)
        };
        // Positive total depth guarantees at least one positive endpoint.
        let start = if entrance.absorption > 0.0 {
            entrance
        } else {
            exit
        };
        let end = if exit.absorption > 0.0 {
            exit
        } else {
            entrance
        };
        let emission = weighted_source(start, upstream) + weighted_source(end, downstream);
        match limit {
            EmissionLimit::Unattenuated => emission.min(unattenuated),
            EmissionLimit::Unbounded => emission,
        }
    };
    let outgoing = if tau > 700.0 && incident > 0.0 {
        (incident.ln() - tau).exp() + emitted
    } else {
        incident.mul_add(transmission, emitted)
    };
    ensure!(outgoing.is_finite(), "unrepresentable outgoing intensity");
    Ok(outgoing)
}

/// Advances intensity from the upstream to the current sample, using a quadratic
/// source function in optical depth through those samples and the downstream one.
/// Supply samples in propagation order and the two adjacent lengths in cm.
/// Each interval's optical depth uses the trapezoidal mean opacity.
///
/// With [`EmissionLimit::Unattenuated`], bracket the emission between zero and
/// the greater endpoint emissivity times the traversed length. An unconstrained
/// quadratic can give a negative intensity. When a sample has nonpositive
/// opacity or the optical-depth spacing degenerates, use [`two_endpoint_segment`].
///
/// # Errors
///
/// Requires finite inputs, nonnegative emissivities, incident intensity and
/// lengths, and representable optical depths and outgoing intensity.
pub fn three_point_segment(
    incident: f64,
    samples: [&LineCoefficients; 3],
    lengths: [f64; 2],
    limit: EmissionLimit,
) -> Result<f64> {
    let [upstream, current, downstream] = samples;
    let [length, downstream_length] = lengths;
    ensure!(
        [incident, length, downstream_length]
            .iter()
            .all(|value| value.is_finite() && *value >= 0.0),
        "invalid three-point segment input"
    );
    for sample in samples {
        sample.validate()?;
    }
    if lengths.contains(&0.0) || samples.iter().any(|sample| sample.absorption <= 0.0) {
        return two_endpoint_segment(incident, upstream, current, length, limit);
    }

    let tau = upstream.absorption.midpoint(current.absorption) * length;
    let downstream_tau = current.absorption.midpoint(downstream.absorption) * downstream_length;
    ensure!(
        tau.is_finite() && downstream_tau.is_finite(),
        "unrepresentable segment optical depth"
    );
    let spacing = downstream_tau / tau;
    if tau == 0.0 || spacing == 0.0 {
        return two_endpoint_segment(incident, upstream, current, length, limit);
    }
    let attenuation = (-tau).exp();
    let absorbed = -(-tau).exp_m1();
    let (upstream_weight, curvature) = quadratic_moments(tau, attenuation, absorbed);
    let upstream_correction = -curvature / (1.0 + spacing);
    let downstream_correction = upstream_correction / spacing;
    let linear = weighted_source(upstream, upstream_weight)
        + weighted_source(current, absorbed - upstream_weight);
    let correction = (weighted_source(current, upstream_correction)
        - weighted_source(upstream, upstream_correction))
        + (weighted_source(current, downstream_correction)
            - weighted_source(downstream, downstream_correction));
    let emission = linear + correction;
    let emission = match limit {
        EmissionLimit::Unattenuated => {
            emission.clamp(0.0, upstream.emissivity.max(current.emissivity) * length)
        }
        EmissionLimit::Unbounded => emission,
    };
    let outgoing = transmitted_intensity(incident, tau) + emission;
    ensure!(outgoing.is_finite(), "unrepresentable outgoing intensity");
    Ok(outgoing)
}

fn quadratic_moments(tau: f64, attenuation: f64, absorbed: f64) -> (f64, f64) {
    if tau <= 0.5 {
        // Integrate the exponential series against the linear and curvature terms.
        let mut term = 1.0;
        let (mut upstream, mut curvature) = (0.5, 1.0 / 6.0);
        for k in 1..=16 {
            let k = f64::from(k);
            term *= -tau / k;
            upstream += term / (k + 2.0);
            curvature += term / ((k + 2.0) * (k + 3.0));
        }
        (tau * upstream, -tau * curvature)
    } else {
        let upstream = absorbed / tau - attenuation;
        (upstream, (2.0 / tau - 1.0).mul_add(upstream, -attenuation))
    }
}

fn weighted_source(endpoint: &LineCoefficients, weight: f64) -> f64 {
    if weight == 0.0 || endpoint.emissivity == 0.0 {
        return 0.0;
    }
    let source = endpoint.emissivity / endpoint.absorption;
    if source.is_finite() {
        weight * source
    } else {
        (weight.ln() + endpoint.emissivity.ln() - endpoint.absorption.ln()).exp()
    }
}
