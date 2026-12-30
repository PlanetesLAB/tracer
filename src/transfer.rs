//! Monochromatic formal radiative transfer, short characteristics, upwind
//! interpolation, characteristic sweeps, and successive orders of scattering.

use std::error::Error;
use std::mem;

use thiserror::Error;

use crate::line::LineCoefficients;

/// Errors returned by short-characteristic transfer, sweeps, and scattering solvers.
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum TransferError {
    #[error("upstream crossings ({crossings}) and stencil flags ({flags}) differ in count")]
    StencilFlagLengthMismatch { crossings: usize, flags: usize },

    #[error("no available upstream intensity stencil")]
    NoUpstreamStencil,

    #[error("sweep target {target} is out of range or already populated")]
    InvalidSweepTarget { target: usize },

    #[error("expected {expected} coefficient samples for {crossings} crossings, got {actual}")]
    CoefficientCountMismatch {
        crossings: usize,
        expected: usize,
        actual: usize,
    },

    #[error("unrepresentable non-finite sweep intensity")]
    UnrepresentableIntensity,

    #[error("unsupported upwind polynomial stencil ({position}, {azimuth})")]
    UnsupportedPolynomialStencil { position: usize, azimuth: usize },

    #[error("scattering did not converge in {max_orders} orders")]
    ScatteringDidNotConverge { max_orders: usize },

    #[error("transfer callback failed: {0}")]
    Callback(#[source] Box<dyn Error + Send + Sync>),
}

/// The path from an available upstream intensity stencil to the current point.
#[derive(Clone, Copy, Debug)]
pub struct ShortCharacteristic<'a> {
    upstream_distances_cm: &'a [f64],
    downstream_distance_cm: Option<f64>,
}

impl<'a> ShortCharacteristic<'a> {
    /// Selects the nearest upstream crossing with a complete intensity stencil.
    ///
    /// Distances are measured in $\mathrm{cm}$ from the current point, nearest
    /// first. Supply the first downwind crossing distance when a downstream
    /// source sample is available for parabolic integration.
    ///
    /// # Errors
    /// Returns [`TransferError::StencilFlagLengthMismatch`] or
    /// [`TransferError::NoUpstreamStencil`].
    pub fn new(
        upstream_distances_cm: &'a [f64],
        stencil_available: &[bool],
        downstream_distance_cm: Option<f64>,
    ) -> Result<Self, TransferError> {
        if upstream_distances_cm.len() != stencil_available.len() {
            return Err(TransferError::StencilFlagLengthMismatch {
                crossings: upstream_distances_cm.len(),
                flags: stencil_available.len(),
            });
        }
        let Some(upstream) = stencil_available.iter().position(|&available| available) else {
            return Err(TransferError::NoUpstreamStencil);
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

    /// Returns segment lengths in $\mathrm{cm}$, in propagation order toward
    /// the current point.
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

    /// Returns the distance in $\mathrm{cm}$ from the current point to the
    /// first downwind crossing, when a downstream source sample is available.
    #[must_use]
    pub const fn downstream_distance(&self) -> Option<f64> {
        self.downstream_distance_cm
    }
}

/// Specific intensities at one frequency during an ordered short-characteristic sweep.
#[derive(Clone, Debug, PartialEq)]
pub struct CharacteristicSweep {
    intensities: Vec<Option<f64>>,
}

impl CharacteristicSweep {
    /// Starts a sweep with known boundary intensities and unset interior slots.
    /// Indices identify the host's spatial and directional samples.
    #[must_use]
    pub fn new(intensities: Vec<Option<f64>>) -> Self {
        Self { intensities }
    }

    /// Fills one target with [`linear_short_characteristic`] along a short
    /// characteristic.
    ///
    /// Supply upstream crossing distances in $\mathrm{cm}$ (nearest first) and
    /// coefficients at the target followed by those at each crossing in the
    /// same order. The callback receives a crossing index and the current
    /// intensities and returns the interpolated incident intensity or `None` if
    /// any required sample is still unset.
    ///
    /// # Errors
    /// Returns [`TransferError`] for an invalid target, mismatched coefficient
    /// count, missing upstream stencil, callback error, or non-finite result.
    pub fn advance(
        &mut self,
        target: usize,
        upstream_distances_cm: &[f64],
        coefficients: &[LineCoefficients],
        limit: EmissionLimit,
        upstream_intensity: impl FnMut(
            usize,
            &[Option<f64>],
        ) -> Result<Option<f64>, Box<dyn Error + Send + Sync>>,
    ) -> Result<f64, TransferError> {
        self.advance_with(
            target,
            upstream_distances_cm,
            coefficients,
            upstream_intensity,
            |mut intensity, path, samples| {
                for (length, pair) in path.segment_lengths().zip(samples.windows(2).rev()) {
                    intensity =
                        linear_short_characteristic(intensity, &pair[1], &pair[0], length, limit);
                }
                intensity
            },
        )
    }

    /// Fills one target using [`parabolic_short_characteristic`] along the
    /// characteristic.
    ///
    /// Each segment uses the next crossing's coefficients as its third sample.
    /// Supply the distance in $\mathrm{cm}$ beyond the target and the
    /// coefficients there as `downstream`; with `None`, the final segment uses
    /// [`linear_short_characteristic`].
    ///
    /// # Errors
    /// Returns the same errors as [`Self::advance`].
    pub fn advance_parabolic(
        &mut self,
        target: usize,
        upstream_distances_cm: &[f64],
        coefficients: &[LineCoefficients],
        downstream: Option<(f64, &LineCoefficients)>,
        limit: EmissionLimit,
        upstream_intensity: impl FnMut(
            usize,
            &[Option<f64>],
        ) -> Result<Option<f64>, Box<dyn Error + Send + Sync>>,
    ) -> Result<f64, TransferError> {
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
                        parabolic_short_characteristic(
                            intensity,
                            [&pair[1], &pair[0], next_sample],
                            [length, next_length],
                            limit,
                        )
                    } else {
                        linear_short_characteristic(intensity, &pair[1], &pair[0], length, limit)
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
        mut upstream_intensity: impl FnMut(
            usize,
            &[Option<f64>],
        ) -> Result<Option<f64>, Box<dyn Error + Send + Sync>>,
        integrate: impl FnOnce(f64, &ShortCharacteristic<'_>, &[LineCoefficients]) -> f64,
    ) -> Result<f64, TransferError> {
        if !matches!(self.intensities.get(target), Some(None)) {
            return Err(TransferError::InvalidSweepTarget { target });
        }
        if coefficients.len() != upstream_distances_cm.len() + 1 {
            return Err(TransferError::CoefficientCountMismatch {
                crossings: upstream_distances_cm.len(),
                expected: upstream_distances_cm.len() + 1,
                actual: coefficients.len(),
            });
        }

        for upstream in 0..upstream_distances_cm.len() {
            let Some(incident) =
                upstream_intensity(upstream, &self.intensities).map_err(TransferError::Callback)?
            else {
                continue;
            };
            let path = ShortCharacteristic {
                upstream_distances_cm: &upstream_distances_cm[..=upstream],
                downstream_distance_cm: None,
            };
            let intensity = integrate(incident, &path, &coefficients[..=upstream + 1]);
            if !intensity.is_finite() {
                return Err(TransferError::UnrepresentableIntensity);
            }
            self.intensities[target] = Some(intensity);
            return Ok(intensity);
        }
        Err(TransferError::NoUpstreamStencil)
    }

    /// Returns the available intensities in the host's index order.
    #[must_use]
    pub fn intensities(&self) -> &[Option<f64>] {
        &self.intensities
    }
}

/// Trilinear upwind interpolation of incident specific intensity at a crossing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UpwindInterpolation {
    fractions: [f64; 3],
}

impl UpwindInterpolation {
    /// Prepares linear interpolation in position along the crossing surface,
    /// local direction cosine, and local azimuth, in that order. Fraction zero
    /// selects the first sample and one selects the second.
    #[must_use]
    pub const fn linear(fractions: [f64; 3]) -> Self {
        Self { fractions }
    }

    /// Interpolates eight samples indexed by `[position][direction_cosine][azimuth]`.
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

/// Polynomial upwind interpolation of incident specific intensity on a radial shell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PolynomialUpwindInterpolation<const POSITION: usize, const AZIMUTH: usize> {
    position_weights: [f64; POSITION],
    azimuth_weights: [f64; AZIMUTH],
    direction_cosine_fraction: f64,
}

impl<const POSITION: usize, const AZIMUTH: usize> PolynomialUpwindInterpolation<POSITION, AZIMUTH> {
    /// Prepares Lagrange polynomial interpolation in polar position and local
    /// azimuth, with linear interpolation in the local direction cosine.
    ///
    /// Unwrap azimuths across the periodic seam before supplying coordinates.
    /// With two or three nodes, the first pair brackets the crossing; with four
    /// nodes, the middle pair brackets it.
    ///
    /// # Errors
    /// Returns [`TransferError::UnsupportedPolynomialStencil`] unless
    /// `(POSITION, AZIMUTH)` is `(4, 4)`, `(3, 4)`, `(2, 4)`, or `(4, 2)`.
    pub fn new(
        position_nodes: [f64; POSITION],
        position: f64,
        direction_cosine_fraction: f64,
        azimuth_nodes: [f64; AZIMUTH],
        azimuth: f64,
    ) -> Result<Self, TransferError> {
        if !matches!((POSITION, AZIMUTH), (2..=4, 4) | (4, 2)) {
            return Err(TransferError::UnsupportedPolynomialStencil {
                position: POSITION,
                azimuth: AZIMUTH,
            });
        }
        Ok(Self {
            position_weights: upwind_weights(position_nodes, position),
            azimuth_weights: upwind_weights(azimuth_nodes, azimuth),
            direction_cosine_fraction,
        })
    }

    /// Interpolates samples indexed by `[position][direction_cosine][azimuth]`.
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

/// Mean transmission $(1 - e^{-\tau}) / \tau$ from uniformly distributed emission
/// sites to the exit of a segment with optical depth $\tau$.
#[must_use]
pub fn mean_transmission(tau: f64) -> f64 {
    if tau == 0.0 {
        1.0
    } else if tau > 700.0 {
        tau.recip()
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

/// Advances specific intensity through one segment with piecewise-constant
/// coefficients.
///
/// Apply segments in propagation order starting at the incident boundary.
/// Supply emissivity $j_\nu$ in $\mathrm{erg\,s^{-1}\,cm^{-3}\,Hz^{-1}\,sr^{-1}}$,
/// signed net absorption $\alpha_\nu$ in $\mathrm{cm^{-1}}$, and length in $\mathrm{cm}$.
/// Incident and returned intensities are in $\mathrm{erg\,s^{-1}\,cm^{-2}\,Hz^{-1}\,sr^{-1}}$.
///
/// At zero opacity the intensity increases by $j_\nu L$. Negative opacity gives
/// unsaturated exponential amplification.
#[must_use]
pub fn piecewise_constant_step(
    incident: f64,
    emissivity: f64,
    absorption: f64,
    length: f64,
) -> f64 {
    if length == 0.0 || (incident == 0.0 && emissivity == 0.0) {
        return incident;
    }

    let tau = absorption * length;
    if tau.abs() <= 1e-4 {
        // 4-term Taylor series for (1 - exp(-tau)) / tau is accurate to < 1e-17 for |tau| <= 1e-4.
        let mean_t = 1.0 - tau * (0.5 - tau * (1.0 / 6.0 - tau * (1.0 / 24.0)));
        let exp_neg = 1.0 - tau * mean_t;
        return incident.mul_add(exp_neg, emissivity * (length * mean_t));
    }
    if tau > 700.0 {
        let transmitted = transmitted_intensity(incident, tau);
        let emitted = if emissivity == 0.0 {
            0.0
        } else {
            emissivity / absorption
        };
        return transmitted + emitted;
    }
    if tau < -700.0 {
        let transmitted = transmitted_intensity(incident, tau);
        let emitted = if emissivity == 0.0 {
            0.0
        } else {
            (emissivity.ln() - (-absorption).ln() - tau).exp()
        };
        return transmitted + emitted;
    }
    if tau > 1.0 {
        // Single exp(-tau) evaluation; no cancellation in 1 - exp(-tau) when tau > 1.
        let exp_neg = (-tau).exp();
        let emitted = if emissivity == 0.0 {
            0.0
        } else {
            (emissivity / absorption) * (1.0 - exp_neg)
        };
        return incident.mul_add(exp_neg, emitted);
    }
    // Single exp_m1(-tau) evaluation covers both transmission and emission for -700 <= tau <= 1.
    let one_minus_exp = -(-tau).exp_m1();
    let exp_neg = 1.0 - one_minus_exp;
    let emitted = if emissivity == 0.0 {
        0.0
    } else {
        emissivity * (length * (one_minus_exp / tau))
    };
    incident.mul_add(exp_neg, emitted)
}

/// Averages specific intensity along a uniform segment starting with `incident`
/// at its entrance. Supply total emissivity including any scattering
/// contribution; units follow [`piecewise_constant_step`].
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

/// Evaluates the local self-segment effective intensity and diagonal ALI escape fraction
/// $(I_{\mathrm{eff}},\, 1 - \Lambda^{*})$ for a piecewise-constant segment of length
/// `length_cm` ($\mathrm{cm}$) containing continuum and line opacity.
///
/// With `use_ali = true`, $\alpha_{\mathrm{line}} > 0$,
/// $\alpha_{\mathrm{tot}} = \alpha_{\mathrm{cont}} + \alpha_{\mathrm{line}} > 0$, and
/// `length_cm > 0.0`, decomposes the segment exit intensity
/// $I_{\mathrm{out}} = I_{\mathrm{eff}} + \Lambda^{*} S_{\mathrm{line}}$ into the
/// external-plus-continuum contribution
/// $I_{\mathrm{eff}} = I_{\mathrm{in}} e^{-\tau} + j_{\mathrm{cont}} (1 - e^{-\tau}) / \alpha_{\mathrm{tot}}$
/// and the complement of the diagonal operator
/// $1 - \Lambda^{*} = (\alpha_{\mathrm{cont}} + \alpha_{\mathrm{line}} e^{-\tau}) / \alpha_{\mathrm{tot}}$.
///
/// When `use_ali = false` or any positivity condition fails, falls back to ordinary
/// Lambda iteration via [`piecewise_constant_step`] with escape fraction $1$.
///
/// Emissivities are in $\mathrm{erg\,s^{-1}\,cm^{-3}\,Hz^{-1}\,sr^{-1}}$, absorption
/// coefficients in $\mathrm{cm}^{-1}$, and intensities in
/// $\mathrm{erg\,s^{-1}\,cm^{-2}\,Hz^{-1}\,sr^{-1}}$.
#[must_use]
#[inline]
pub fn diagonal_ali_step(
    incident: f64,
    continuum_emissivity: f64,
    continuum_extinction: f64,
    line_emissivity: f64,
    line_absorption: f64,
    length_cm: f64,
    use_ali: bool,
) -> (f64, f64) {
    let total_absorption = continuum_extinction + line_absorption;
    if use_ali && line_absorption > 0.0 && total_absorption > 0.0 && length_cm > 0.0 {
        let tau = total_absorption * length_cm;
        let exp_neg = if tau > 700.0 { 0.0 } else { (-tau).exp() };
        let continuum_term = if continuum_emissivity == 0.0 {
            0.0
        } else if tau > 1.0 {
            (continuum_emissivity / total_absorption) * -(-tau).exp_m1()
        } else {
            continuum_emissivity * length_cm * mean_transmission(tau)
        };
        (
            incident * exp_neg + continuum_term,
            (continuum_extinction + line_absorption * exp_neg) / total_absorption,
        )
    } else {
        (
            piecewise_constant_step(
                incident,
                continuum_emissivity + line_emissivity,
                total_absorption,
                length_cm,
            ),
            1.0,
        )
    }
}

/// Treatment of the interpolated emission in a short-characteristic formal step.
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
    /// Piecewise-constant source function ([`piecewise_constant_step`]).
    PiecewiseConstant,
    /// Linear source function in optical depth ([`linear_short_characteristic`]).
    Linear(EmissionLimit),
    /// Parabolic source function in optical depth ([`parabolic_short_characteristic`]).
    Parabolic(EmissionLimit),
}

impl FormalTransferMethod {
    /// Recommends a formal integrator from the segment optical depth
    /// $\tau_{\rm cell}$ and whether a downstream sample is available.
    ///
    /// Selects [`Self::PiecewiseConstant`] for $\tau_{\rm cell}\le0.1$,
    /// [`Self::Linear`] for $0.1<\tau_{\rm cell}\le0.5$ or when no downstream
    /// sample is available, and [`Self::Parabolic`] with
    /// [`EmissionLimit::Unattenuated`] for $\tau_{\rm cell}>0.5$ when a
    /// downstream sample is available. Callers may construct any variant
    /// explicitly.
    #[must_use]
    pub fn select(cell_optical_depth: f64, has_downstream: bool) -> Self {
        let tau = cell_optical_depth.abs();
        if tau <= 0.1 {
            Self::PiecewiseConstant
        } else if tau > 0.5 && has_downstream {
            Self::Parabolic(EmissionLimit::Unattenuated)
        } else {
            Self::Linear(EmissionLimit::Unbounded)
        }
    }
}

/// Advances intensity across a segment using a linear source function in
/// optical depth (linear short characteristic).
///
/// Units follow [`piecewise_constant_step`]. Optical depth uses the trapezoidal
/// mean absorption. When only one endpoint has positive opacity, its source
/// function supplies both endpoints.
///
/// For $\tau\le10^{-9}$ the emission is the trapezoidal emissivity integral.
/// For $\tau\le10^{-6}$ the incident transmission is $1-\tau$; this branch
/// approximates weak inversions and gives only first-order gain at large
/// negative depth.
#[must_use]
pub fn linear_short_characteristic(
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

/// Advances intensity from the upstream to the current sample using a parabolic
/// source function in optical depth through `[upstream, current, downstream]`.
///
/// Supply samples in propagation order and the two adjacent lengths in
/// $\mathrm{cm}$. Each interval's optical depth uses the trapezoidal mean
/// opacity. Falls back to [`linear_short_characteristic`] when a sample has
/// nonpositive opacity or the optical-depth spacing degenerates.
#[must_use]
pub fn parabolic_short_characteristic(
    incident: f64,
    samples: [&LineCoefficients; 3],
    lengths: [f64; 2],
    limit: EmissionLimit,
) -> f64 {
    let [upstream, current, downstream] = samples;
    let [length, downstream_length] = lengths;
    if lengths.contains(&0.0) || samples.iter().any(|sample| sample.absorption <= 0.0) {
        return linear_short_characteristic(incident, upstream, current, length, limit);
    }

    let tau = upstream.absorption.midpoint(current.absorption) * length;
    let downstream_tau = current.absorption.midpoint(downstream.absorption) * downstream_length;
    let spacing = downstream_tau / tau;
    if tau == 0.0 || spacing == 0.0 {
        return linear_short_characteristic(incident, upstream, current, length, limit);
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

/// Sums the emissivity from successive orders of scattering.
///
/// Supply `first_order` as the emissivity from photons scattered once. The
/// callback transports only the previous order and writes the next scattered
/// emissivity into a zeroed buffer in the same cell and frequency order.
/// Emissivities are in $\mathrm{erg\,s^{-1}\,cm^{-3}\,Hz^{-1}\,sr^{-1}}$.
///
/// Stops when the latest order is at most `relative_tolerance` times the
/// accumulated emissivity in every component. The limit `max_orders` includes
/// the first order. See [Baes & Dejonghe (2001)](https://scixplorer.org/abs/2001MNRAS.326..722B).
///
/// # Errors
/// Propagates callback errors as [`TransferError::Callback`] and returns
/// [`TransferError::ScatteringDidNotConverge`] if the sum fails to meet the
/// stopping criterion within `max_orders`.
pub fn successive_scattering_orders(
    first_order: Vec<f64>,
    mut scatter: impl FnMut(&[f64], &mut [f64]) -> Result<(), Box<dyn Error + Send + Sync>>,
    relative_tolerance: f64,
    max_orders: usize,
) -> Result<Vec<f64>, TransferError> {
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
            scatter(&latest, &mut next).map_err(TransferError::Callback)?;
            mem::swap(&mut latest, &mut next);
        }
    }
    Err(TransferError::ScatteringDidNotConverge { max_orders })
}

#[cfg(test)]
mod tests {
    use super::{EmissionLimit, FormalTransferMethod};
    use super::{diagonal_ali_step, mean_transmission, piecewise_constant_step};

    #[test]
    fn formal_transfer_selector_follows_optical_depth_and_stencil() {
        assert_eq!(
            FormalTransferMethod::select(0.05, true),
            FormalTransferMethod::PiecewiseConstant
        );
        assert_eq!(
            FormalTransferMethod::select(0.3, true),
            FormalTransferMethod::Linear(EmissionLimit::Unbounded)
        );
        assert_eq!(
            FormalTransferMethod::select(5.0, false),
            FormalTransferMethod::Linear(EmissionLimit::Unbounded)
        );
        assert_eq!(
            FormalTransferMethod::select(5.0, true),
            FormalTransferMethod::Parabolic(EmissionLimit::Unattenuated)
        );
    }

    #[test]
    fn mean_transmission_covers_thin_moderate_and_opaque_limits() {
        assert_eq!(mean_transmission(0.0), 1.0);
        let tau = 0.25;
        assert!((mean_transmission(tau) - (1.0 - (-tau).exp()) / tau).abs() < 1e-15);
        assert!((mean_transmission(1000.0) - 1e-3).abs() < 1e-18);
    }

    #[test]
    fn diagonal_ali_step_reconstructs_piecewise_constant_intensity() {
        let length = 1.5e13;
        let incident = 2.3e-16;
        let s_cont = 1.1e-15;
        let s_line = 4.7e-15;

        for tau_tot in [1e-6, 0.4, 3.5, 900.0] {
            let a_cont = 0.25 * tau_tot / length;
            let a_line = 0.75 * tau_tot / length;
            let j_cont = s_cont * a_cont;
            let j_line = s_line * a_line;

            let (i_eff, esc) =
                diagonal_ali_step(incident, j_cont, a_cont, j_line, a_line, length, true);
            let lambda_star = 1.0 - esc;
            let reconstructed = lambda_star.mul_add(s_line, i_eff);
            let exact = piecewise_constant_step(incident, j_cont + j_line, a_cont + a_line, length);
            assert!(
                (reconstructed - exact).abs() <= 1e-13 * exact.abs().max(1e-300),
                "tau={tau_tot}: reconstructed={reconstructed}, exact={exact}"
            );

            // Ordinary Lambda iteration fallback (use_ali = false) matches piecewise_constant_step.
            let (i_li, esc_li) =
                diagonal_ali_step(incident, j_cont, a_cont, j_line, a_line, length, false);
            assert_eq!(esc_li, 1.0);
            assert_eq!(i_li, exact);
        }
    }
}
