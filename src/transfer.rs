//! Monochromatic radiative transfer along a ray.

use anyhow::Result;
use anyhow::ensure;

use crate::line::LineCoefficients;

/// The path from an available upstream intensity stencil to the current point.
pub struct ShortCharacteristic<'a> {
    upstream_distances_cm: &'a [f64],
    downstream_distance_cm: Option<f64>,
}

impl<'a> ShortCharacteristic<'a> {
    /// Selects the nearest upstream crossing with a complete intensity stencil.
    /// Supply distances in cm measured from the current point, nearest first.
    /// Each availability flag indicates whether all samples of that crossing's
    /// stencil can be used. Supply the first downwind crossing distance when
    /// a downstream source sample is available for quadratic integration.
    ///
    /// # Errors
    ///
    /// Requires one flag per crossing, strictly increasing upstream distances,
    /// finite positive distances, and at least one complete upstream stencil.
    pub fn new(
        upstream_distances_cm: &'a [f64],
        stencil_available: &[bool],
        downstream_distance_cm: Option<f64>,
    ) -> Result<Self> {
        ensure!(
            upstream_distances_cm.len() == stencil_available.len(),
            "upstream crossings and stencil flags differ in count"
        );
        Self::validate_upstream_distances(upstream_distances_cm)?;
        ensure!(
            downstream_distance_cm.is_none_or(|distance| distance.is_finite() && distance > 0.0),
            "invalid downstream crossing distance"
        );
        let Some(upstream) = stencil_available.iter().position(|&available| available) else {
            anyhow::bail!("no available upstream intensity stencil");
        };
        Ok(Self {
            upstream_distances_cm: &upstream_distances_cm[..=upstream],
            downstream_distance_cm,
        })
    }

    /// Returns the selected upstream crossing's index in the input slices.
    #[must_use]
    pub fn upstream(&self) -> usize {
        self.upstream_distances_cm.len() - 1
    }

    /// Returns segment lengths in cm, in propagation order toward the current
    /// point. All crossings between the selected crossing and the current point
    /// serve as segment endpoints.
    pub fn segment_lengths(&self) -> impl ExactSizeIterator<Item = f64> + '_ {
        (0..self.upstream_distances_cm.len()).rev().map(|index| {
            let downstream = if index == 0 {
                0.0
            } else {
                self.upstream_distances_cm[index - 1]
            };
            self.upstream_distances_cm[index] - downstream
        })
    }

    /// Returns the distance in cm from the current point to the first downwind
    /// crossing, when a downstream source sample is available.
    #[must_use]
    pub fn downstream_distance(&self) -> Option<f64> {
        self.downstream_distance_cm
    }

    fn validate_upstream_distances(distances: &[f64]) -> Result<()> {
        ensure!(
            distances
                .iter()
                .all(|&distance| distance.is_finite() && distance > 0.0)
                && distances.windows(2).all(|pair| pair[0] < pair[1]),
            "invalid upstream crossing distances"
        );
        Ok(())
    }
}

/// The specific intensities at one frequency during an ordered grid sweep.
pub struct DirectionalSweep {
    intensities: Vec<Option<f64>>,
}

impl DirectionalSweep {
    /// Starts a sweep with known boundary intensities and unset interior slots.
    /// Indices identify the host's spatial and directional samples.
    ///
    /// # Errors
    ///
    /// Requires every supplied intensity to be finite and nonnegative.
    pub fn new(intensities: Vec<Option<f64>>) -> Result<Self> {
        ensure!(
            intensities
                .iter()
                .flatten()
                .all(|&intensity| intensity.is_finite() && intensity >= 0.0),
            "invalid sweep boundary intensity"
        );
        Ok(Self { intensities })
    }

    /// Fills one target with the two-endpoint solution along a short characteristic.
    /// Supply upstream crossing distances in cm, nearest first, and coefficients
    /// at the target followed by the coefficients at those crossings in the same
    /// order. The host calls this method in its sweep order.
    ///
    /// The callback receives a crossing index and the current intensities. It
    /// returns an incident intensity from the crossing's stencil, or `None`
    /// if any required sample is unset. The first available stencil supplies the
    /// incident intensity. The target is filled only after successful transfer.
    ///
    /// # Errors
    ///
    /// Requires an unset target, strictly increasing finite positive distances,
    /// one coefficient sample per point, and a usable upstream intensity.
    /// Propagates stencil and segment transfer errors.
    pub fn advance(
        &mut self,
        target: usize,
        upstream_distances_cm: &[f64],
        coefficients: &[LineCoefficients],
        limit: EmissionLimit,
        mut upstream_intensity: impl FnMut(usize, &[Option<f64>]) -> Result<Option<f64>>,
    ) -> Result<f64> {
        ensure!(
            matches!(self.intensities.get(target), Some(None)),
            "sweep target is out of range or already set"
        );
        ensure!(
            coefficients.len() == upstream_distances_cm.len() + 1,
            "short characteristic points and coefficients differ in count"
        );
        ShortCharacteristic::validate_upstream_distances(upstream_distances_cm)?;

        for upstream in 0..upstream_distances_cm.len() {
            let Some(mut intensity) = upstream_intensity(upstream, &self.intensities)? else {
                continue;
            };
            let path = ShortCharacteristic {
                upstream_distances_cm: &upstream_distances_cm[..=upstream],
                downstream_distance_cm: None,
            };
            let endpoints = coefficients[..=upstream + 1].windows(2).rev();
            for (length, pair) in path.segment_lengths().zip(endpoints) {
                intensity = two_endpoint_segment(intensity, &pair[1], &pair[0], length, limit)?;
            }
            self.intensities[target] = Some(intensity);
            return Ok(intensity);
        }
        anyhow::bail!("no available upstream intensity stencil")
    }

    /// Returns the available intensities in the host's index order.
    #[must_use]
    pub fn intensities(&self) -> &[Option<f64>] {
        &self.intensities
    }
}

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
        let along_surface = samples.map(|directions| {
            let azimuth_samples = directions.map(|pair| linear_intensity(pair, azimuth));
            linear_intensity(azimuth_samples, direction_cosine)
        });
        Ok(linear_intensity(along_surface, position))
    }
}

/// Polynomial interpolation of the incident specific intensity on a radial shell.
pub struct PolynomialUpwindInterpolation<const POSITION: usize, const AZIMUTH: usize> {
    position_weights: [f64; POSITION],
    azimuth_weights: [f64; AZIMUTH],
    direction_cosine_fraction: f64,
}

impl<const POSITION: usize, const AZIMUTH: usize> PolynomialUpwindInterpolation<POSITION, AZIMUTH> {
    /// Prepares polynomial interpolation in polar position and local azimuth,
    /// with linear interpolation in the local direction cosine.
    /// Unwrap azimuths across the periodic seam before supplying the coordinates.
    /// Node arrays may increase or decrease. With two or three nodes, the first
    /// pair brackets the crossing. With four nodes, the middle pair brackets it.
    ///
    /// # Errors
    ///
    /// Requires $(4,4)$, $(3,4)$, $(2,4)$, or $(4,2)$ position and azimuth node counts,
    /// finite strictly monotone nodes with finite spans, a crossing within each
    /// bracketing pair, finite interpolation weights, and a direction-cosine
    /// fraction in $[0,1]$.
    pub fn new(
        position_nodes: [f64; POSITION],
        position: f64,
        direction_cosine_fraction: f64,
        azimuth_nodes: [f64; AZIMUTH],
        azimuth: f64,
    ) -> Result<Self> {
        ensure!(
            matches!((POSITION, AZIMUTH), (2..=4, 4) | (4, 2)),
            "unsupported upstream polynomial stencil"
        );
        ensure!(
            (0.0..=1.0).contains(&direction_cosine_fraction),
            "invalid upstream direction-cosine fraction"
        );
        Ok(Self {
            position_weights: upwind_weights(position_nodes, position)?,
            azimuth_weights: upwind_weights(azimuth_nodes, azimuth)?,
            direction_cosine_fraction,
        })
    }

    /// Interpolates samples indexed by position, direction cosine, and azimuth.
    /// Negative results are clipped to zero after the full interpolation.
    ///
    /// # Errors
    ///
    /// Requires finite nonnegative samples and a finite interpolated result.
    pub fn intensity(&self, samples: [[[f64; AZIMUTH]; 2]; POSITION]) -> Result<f64> {
        ensure!(
            samples
                .iter()
                .flatten()
                .flatten()
                .all(|&value| value.is_finite() && value >= 0.0),
            "invalid upstream intensity"
        );
        let intensity = self
            .azimuth_weights
            .iter()
            .enumerate()
            .map(|(azimuth, &azimuth_weight)| {
                let along_surface: f64 = samples
                    .iter()
                    .zip(self.position_weights)
                    .map(|(directions, position_weight)| {
                        let pair = [directions[0][azimuth], directions[1][azimuth]];
                        position_weight * linear_intensity(pair, self.direction_cosine_fraction)
                    })
                    .sum();
                azimuth_weight * along_surface
            })
            .sum::<f64>();
        ensure!(intensity.is_finite(), "upstream intensity overflow");
        Ok(intensity.max(0.0))
    }
}

fn linear_intensity([first, second]: [f64; 2], fraction: f64) -> f64 {
    if fraction <= 0.5 {
        fraction.mul_add(second - first, first)
    } else {
        (1.0 - fraction).mul_add(first - second, second)
    }
}

fn upwind_weights<const N: usize>(nodes: [f64; N], coordinate: f64) -> Result<[f64; N]> {
    ensure!(
        nodes.iter().all(|node| node.is_finite())
            && (nodes[N - 1] - nodes[0]).is_finite()
            && (nodes.windows(2).all(|pair| pair[0] < pair[1])
                || nodes.windows(2).all(|pair| pair[0] > pair[1])),
        "invalid upstream interpolation nodes"
    );
    let start = usize::from(N == 4);
    let [first, second] = [nodes[start], nodes[start + 1]];
    ensure!(
        (first.min(second)..=first.max(second)).contains(&coordinate),
        "upstream coordinate outside its bracketing nodes"
    );
    let weights = std::array::from_fn(|index| {
        nodes
            .iter()
            .enumerate()
            .filter(|&(other, _)| other != index)
            .map(|(_, &node)| (coordinate - node) / (nodes[index] - node))
            .product::<f64>()
    });
    ensure!(
        weights.iter().all(|weight| weight.is_finite()),
        "upstream interpolation weight overflow"
    );
    Ok(weights)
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
