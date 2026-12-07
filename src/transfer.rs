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
    /// Distances are measured in cm from the current point, nearest first.
    /// Each availability flag indicates whether all samples of that crossing's
    /// stencil can be used. Supply the first downwind crossing distance when
    /// a downstream source sample is available for quadratic integration.
    ///
    /// # Errors
    ///
    /// Requires one flag per crossing and at least one complete upstream stencil.
    pub fn new(
        upstream_distances_cm: &'a [f64],
        stencil_available: &[bool],
        downstream_distance_cm: Option<f64>,
    ) -> Result<Self> {
        ensure!(
            upstream_distances_cm.len() == stencil_available.len(),
            "upstream crossings and stencil flags differ in count"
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
}

/// The specific intensities at one frequency during an ordered grid sweep.
pub struct DirectionalSweep {
    intensities: Vec<Option<f64>>,
}

impl DirectionalSweep {
    /// Starts a sweep with known boundary intensities and unset interior slots.
    /// Indices identify the host's spatial and directional samples.
    #[must_use]
    pub fn new(intensities: Vec<Option<f64>>) -> Self {
        Self { intensities }
    }

    /// Fills one target with the two-endpoint solution along a short characteristic.
    /// Supply upstream crossing distances in cm, nearest first, and coefficients
    /// at the target followed by the coefficients at those crossings in the same
    /// order. The host calls this method in its sweep order.
    ///
    /// The callback receives a crossing index and the current intensities. It
    /// supplies incident intensity from the crossing's stencil, or `None`
    /// if any required sample is unset. The first available stencil supplies the
    /// incident intensity. The target is filled only after successful transfer.
    ///
    /// # Errors
    ///
    /// Returns an error for an occupied target, mismatched points and coefficients,
    /// or a missing upstream stencil.
    /// Propagates stencil errors and reports an unrepresentable result.
    pub fn advance(
        &mut self,
        target: usize,
        upstream_distances_cm: &[f64],
        coefficients: &[LineCoefficients],
        limit: EmissionLimit,
        upstream_intensity: impl FnMut(usize, &[Option<f64>]) -> Result<Option<f64>>,
    ) -> Result<f64> {
        self.advance_with(
            target,
            upstream_distances_cm,
            coefficients,
            upstream_intensity,
            |mut intensity, path, samples| {
                for (length, pair) in path.segment_lengths().zip(samples.windows(2).rev()) {
                    intensity = two_endpoint_segment(intensity, &pair[1], &pair[0], length, limit);
                }
                intensity
            },
        )
    }

    /// Fills one target using [quadratic transfer](three_point_segment) along
    /// the characteristic. Upstream distances, coefficients, and stencil
    /// selection follow [`Self::advance`].
    ///
    /// Each segment uses the next crossing's coefficients as its third sample.
    /// Supply the distance in cm beyond the target and the coefficients there
    /// as `downstream`. With `None`, the final segment uses two-endpoint transfer.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::advance`].
    pub fn advance_quadratic(
        &mut self,
        target: usize,
        upstream_distances_cm: &[f64],
        coefficients: &[LineCoefficients],
        downstream: Option<(f64, &LineCoefficients)>,
        limit: EmissionLimit,
        upstream_intensity: impl FnMut(usize, &[Option<f64>]) -> Result<Option<f64>>,
    ) -> Result<f64> {
        self.advance_with(
            target,
            upstream_distances_cm,
            coefficients,
            upstream_intensity,
            |mut intensity, path, samples| {
                let mut segments = path
                    .segment_lengths()
                    .zip(samples.windows(2).rev())
                    .peekable();
                while let Some((length, pair)) = segments.next() {
                    let next = segments
                        .peek()
                        .map(|&(length, pair)| (length, &pair[0]))
                        .or(downstream);
                    intensity = if let Some((next_length, next_sample)) = next {
                        three_point_segment(
                            intensity,
                            [&pair[1], &pair[0], next_sample],
                            [length, next_length],
                            limit,
                        )
                    } else {
                        two_endpoint_segment(intensity, &pair[1], &pair[0], length, limit)
                    };
                }
                intensity
            },
        )
    }

    fn advance_with(
        &mut self,
        target: usize,
        upstream_distances_cm: &[f64],
        coefficients: &[LineCoefficients],
        mut upstream_intensity: impl FnMut(usize, &[Option<f64>]) -> Result<Option<f64>>,
        integrate: impl FnOnce(f64, &ShortCharacteristic<'_>, &[LineCoefficients]) -> f64,
    ) -> Result<f64> {
        ensure!(
            matches!(self.intensities.get(target), Some(None)),
            "sweep target is out of range or already set"
        );
        ensure!(
            coefficients.len() == upstream_distances_cm.len() + 1,
            "short characteristic points and coefficients differ in count"
        );

        for upstream in 0..upstream_distances_cm.len() {
            let Some(incident) = upstream_intensity(upstream, &self.intensities)? else {
                continue;
            };
            let path = ShortCharacteristic {
                upstream_distances_cm: &upstream_distances_cm[..=upstream],
                downstream_distance_cm: None,
            };
            let intensity = integrate(incident, &path, &coefficients[..=upstream + 1]);
            ensure!(intensity.is_finite(), "unrepresentable sweep intensity");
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
    /// Fraction zero selects the first sample and one selects the second.
    #[must_use]
    pub fn linear(fractions: [f64; 3]) -> Self {
        Self { fractions }
    }

    /// Interpolates the eight samples indexed by position, direction cosine,
    /// and azimuth. The result retains the input intensity units.
    #[must_use]
    pub fn intensity(&self, samples: [[[f64; 2]; 2]; 2]) -> f64 {
        let [position, direction_cosine, azimuth] = self.fractions;
        let along_surface = samples.map(|directions| {
            let azimuth_samples = directions.map(|pair| linear_intensity(pair, azimuth));
            linear_intensity(azimuth_samples, direction_cosine)
        });
        linear_intensity(along_surface, position)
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
    /// supplied as strictly monotone nodes with the crossing inside each bracketing
    /// pair. The fraction runs from the first direction-cosine node to the second.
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
        Ok(Self {
            position_weights: upwind_weights(position_nodes, position),
            azimuth_weights: upwind_weights(azimuth_nodes, azimuth),
            direction_cosine_fraction,
        })
    }

    /// Interpolates samples indexed by position, direction cosine, and azimuth.
    /// Negative results are clipped to zero after the full interpolation.
    #[must_use]
    pub fn intensity(&self, samples: [[[f64; AZIMUTH]; 2]; POSITION]) -> f64 {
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
        intensity.clamp(0.0, f64::INFINITY)
    }
}

fn linear_intensity([first, second]: [f64; 2], fraction: f64) -> f64 {
    if fraction <= 0.5 {
        fraction.mul_add(second - first, first)
    } else {
        (1.0 - fraction).mul_add(first - second, second)
    }
}

fn upwind_weights<const N: usize>(nodes: [f64; N], coordinate: f64) -> [f64; N] {
    std::array::from_fn(|index| {
        nodes
            .iter()
            .enumerate()
            .filter(|&(other, _)| other != index)
            .map(|(_, &node)| (coordinate - node) / (nodes[index] - node))
            .product::<f64>()
    })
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
#[must_use]
pub fn constant_segment(incident: f64, emissivity: f64, absorption: f64, length: f64) -> f64 {
    if length == 0.0 || (incident == 0.0 && emissivity == 0.0) {
        return incident;
    }

    let tau = absorption * length;
    let transmitted = transmitted_intensity(incident, tau);
    let emitted = if emissivity == 0.0 {
        0.0
    } else if tau < -700.0 {
        (emissivity.ln() - (-absorption).ln() - tau).exp()
    } else if tau > 1.0 {
        // In a thick cell j L may overflow even for a finite source function.
        (emissivity / absorption) * -(-tau).exp_m1()
    } else {
        emissivity * (length * mean_transmission(tau))
    };
    transmitted + emitted
}

/// Averages specific intensity along a uniform segment, starting with the
/// incident intensity at its entrance. Supply the total emissivity, including
/// any scattering contribution. Units follow [`constant_segment`].
///
/// At zero extinction the mean is $I_{\mathrm{incident}} + j_\nu L/2$.
#[must_use]
pub fn mean_segment_intensity(incident: f64, emissivity: f64, absorption: f64, length: f64) -> f64 {
    let tau = absorption * length;
    let transmission = mean_transmission(tau);
    let emission_length = if tau.abs() <= 0.125 {
        // Expand the path-averaged emission to retain the thin limit.
        let mut term = 0.5;
        let mut weight = term;
        for order in 3..=11 {
            term *= -tau / f64::from(order);
            weight += term;
        }
        length * weight
    } else {
        (1.0 - transmission) / absorption
    };
    incident.mul_add(transmission, emissivity * emission_length)
}

/// Treatment of the interpolated emission in a formal transfer step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmissionLimit {
    /// Bound emission using the unattenuated emissivity on the traversed interval.
    Unattenuated,
    /// Use the interpolated source-function integral directly.
    Unbounded,
}

/// Formal radiative transfer integrator selected for a ray segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FormalTransferMethod {
    /// Piecewise-constant source function ([`constant_segment`]).
    Constant,
    /// Linear source function in optical depth ([`two_endpoint_segment`]).
    TwoEndpoint(EmissionLimit),
    /// Quadratic source function in optical depth ([`three_point_segment`]).
    ThreePoint(EmissionLimit),
}

impl FormalTransferMethod {
    /// Recommends a formal integrator from the segment optical depth
    /// $\tau_{\rm cell}$ and whether a downstream sample is available.
    ///
    /// Selects [`Self::Constant`] for $\tau_{\rm cell}\le0.1$,
    /// [`Self::TwoEndpoint`] for $0.1<\tau_{\rm cell}\le0.5$ or when no
    /// downstream sample is available, and [`Self::ThreePoint`] with
    /// [`EmissionLimit::Unattenuated`] for $\tau_{\rm cell}>0.5$ when a
    /// downstream sample is available. Callers may construct any variant
    /// explicitly.
    #[must_use]
    pub fn select(cell_optical_depth: f64, has_downstream: bool) -> Self {
        let tau = cell_optical_depth.abs();
        if tau <= 0.1 {
            Self::Constant
        } else if tau > 0.5 && has_downstream {
            Self::ThreePoint(EmissionLimit::Unattenuated)
        } else {
            Self::TwoEndpoint(EmissionLimit::Unbounded)
        }
    }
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
#[must_use]
pub fn two_endpoint_segment(
    incident: f64,
    entrance: &LineCoefficients,
    exit: &LineCoefficients,
    length: f64,
    limit: EmissionLimit,
) -> f64 {
    if length == 0.0 {
        return incident;
    }
    let tau = entrance.absorption.midpoint(exit.absorption) * length;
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
    if tau > 700.0 && incident > 0.0 {
        (incident.ln() - tau).exp() + emitted
    } else {
        incident.mul_add(transmission, emitted)
    }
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
#[must_use]
pub fn three_point_segment(
    incident: f64,
    samples: [&LineCoefficients; 3],
    lengths: [f64; 2],
    limit: EmissionLimit,
) -> f64 {
    let [upstream, current, downstream] = samples;
    let [length, downstream_length] = lengths;
    if lengths.contains(&0.0) || samples.iter().any(|sample| sample.absorption <= 0.0) {
        return two_endpoint_segment(incident, upstream, current, length, limit);
    }

    let tau = upstream.absorption.midpoint(current.absorption) * length;
    let downstream_tau = current.absorption.midpoint(downstream.absorption) * downstream_length;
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
    transmitted_intensity(incident, tau) + emission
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
    (endpoint.emissivity / endpoint.absorption) * weight
}

#[cfg(test)]
mod tests {
    use super::{EmissionLimit, FormalTransferMethod};

    #[test]
    fn formal_transfer_selector_follows_optical_depth_and_stencil() {
        assert_eq!(
            FormalTransferMethod::select(0.05, true),
            FormalTransferMethod::Constant
        );
        assert_eq!(
            FormalTransferMethod::select(0.3, true),
            FormalTransferMethod::TwoEndpoint(EmissionLimit::Unbounded)
        );
        assert_eq!(
            FormalTransferMethod::select(5.0, false),
            FormalTransferMethod::TwoEndpoint(EmissionLimit::Unbounded)
        );
        assert_eq!(
            FormalTransferMethod::select(5.0, true),
            FormalTransferMethod::ThreePoint(EmissionLimit::Unattenuated)
        );
    }
}
