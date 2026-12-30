//! Monochromatic formal radiative transfer, short characteristics, upwind
//! interpolation, characteristic sweeps, and successive orders of scattering.

use std::error::Error;
use std::f64::consts::PI;
use std::mem;

use planetes_ext::physics::photon_occupation;
use planetes_ext::quadrature::gauss_legendre;
use planetes_ext::types::Vec3;
use thiserror::Error;

use crate::excitation::AliTransition;
use crate::line::LineCoefficients;
use crate::radiation::ContinuumEmissivity;
use crate::species::Transition;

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

/// Six-point Gauss–Legendre polar quadrature $(\mu, w_{\mu})$ on $[-1, 1]$ ($\sum w_{\mu} = 2$).
const GAUSS_LEGENDRE_MU_6: [(f64, f64); 6] = [
    (-0.932_469_514_203_152, 0.171_324_492_379_170_36),
    (-0.661_209_386_466_264_5, 0.360_761_573_048_138_6),
    (-0.238_619_186_083_196_93, 0.467_913_934_572_691_04),
    (0.238_619_186_083_196_93, 0.467_913_934_572_691_04),
    (0.661_209_386_466_264_5, 0.360_761_573_048_138_6),
    (0.932_469_514_203_152, 0.171_324_492_379_170_36),
];

/// Relative threshold below which a transition's integrated line opacity and
/// emission are indistinguishable from the fixed continuum and boundary field.
const NONLOCAL_TRANSITION_CONTINUUM_TOL: f64 = 1e-8;

/// Support half-width in Doppler widths for analytic Gaussian skipping along rays.
const ANALYTIC_SUPPORT_WIDTHS: f64 = 8.0;

/// Maximum velocity-gradient substeps per upstream segment during nonlocal sweeps.
const MAX_NONLOCAL_SUBSTEPS: usize = 16;

/// Number of symmetric comoving-frame velocity quadrature points per direction.
const NONLOCAL_N_VELO: usize = 11;

/// Half-span of the comoving-frame velocity quadrature in Doppler widths $b$.
const NONLOCAL_VELO_HALF_SPAN: f64 = 3.5;

/// Bitmask covering all `NONLOCAL_N_VELO` comoving velocity channels.
const ALL_NONLOCAL_VELO_MASK: u16 = (1_u16 << NONLOCAL_N_VELO) - 1;

/// Relative threshold below which an upstream segment's line opacity and
/// emission are treated as a continuum-only step.
const NONLOCAL_SEGMENT_LINE_TOL: f64 = 1e-10;

/// One angular quadrature direction on the unit sphere (forward propagation
/// toward the target cell) paired with its solid-angle weight ($\mathrm{sr}$).
#[derive(Clone, Copy, Debug)]
pub struct AngularDirection {
    /// Unit propagation direction $\hat{\mathbf{n}}$ arriving at the target cell.
    pub direction: Vec3,
    /// Solid-angle weight $\Delta\Omega$ ($\mathrm{sr}$); weights sum to $4\pi$.
    pub solid_angle: f64,
}

/// Builds a tensor-product spherical quadrature rule combining `n_polar`-point
/// Gauss–Legendre polar cosines $\mu \in [-1, 1]$ with `n_azimuth` uniform
/// azimuthal midpoints.
///
/// When `azimuthal_symmetry` is `true`, azimuths are sampled on $[0, \pi]$ and
/// each weight is doubled to account for $\phi \leftrightarrow -\phi$ mirror
/// symmetry (weights still sum to $4\pi$). When `false`, azimuths span $[0, 2\pi]$.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn spherical_quadrature(
    n_polar: usize,
    n_azimuth: usize,
    azimuthal_symmetry: bool,
) -> Vec<AngularDirection> {
    if n_polar == 0 || n_azimuth == 0 {
        return Vec::new();
    }
    let phi_span = if azimuthal_symmetry { PI } else { 2.0 * PI };
    let dphi_weight = 2.0 * PI / n_azimuth as f64;
    let dphi_step = phi_span / n_azimuth as f64;

    let mut dirs = Vec::with_capacity(n_polar * n_azimuth);
    let mut push_ring = |mu: f64, w_mu: f64| {
        let sin_theta = (1.0 - mu * mu).max(0.0).sqrt();
        let solid_angle = w_mu * dphi_weight;
        for q in 0..n_azimuth {
            let phi = (q as f64 + 0.5) * dphi_step;
            dirs.push(AngularDirection {
                direction: Vec3::new(sin_theta * phi.cos(), sin_theta * phi.sin(), mu),
                solid_angle,
            });
        }
    };

    if n_polar == 6 {
        for &(mu, w_mu) in &GAUSS_LEGENDRE_MU_6 {
            push_ring(mu, w_mu);
        }
    } else {
        let (nodes, weights) = gauss_legendre(-1.0, 1.0, n_polar);
        for (&mu, &w_mu) in nodes.iter().zip(weights.iter()) {
            push_ring(mu, w_mu);
        }
    }
    dirs
}

/// One upstream active-cell crossing along an incoming long characteristic,
/// stored in forward propagation order toward the target cell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CharacteristicSegment {
    /// Active-cell index into the cell-major medium arrays.
    pub cell: usize,
    /// Path length through this cell in $\mathrm{cm}$.
    pub length_cm: f64,
    /// Projected gas velocity $\mathbf{v} \cdot \hat{\mathbf{n}}$ ($\mathrm{cm\,s^{-1}}$)
    /// at the segment entrance.
    pub v_in: f64,
    /// Projected gas velocity ($\mathrm{cm\,s^{-1}}$) at the segment midpoint.
    pub v_mid: f64,
    /// Projected gas velocity ($\mathrm{cm\,s^{-1}}$) at the segment exit.
    pub v_out: f64,
}

/// Precomputed incoming long characteristic arriving at a target cell center.
#[derive(Clone, Debug, PartialEq)]
pub struct CharacteristicRay {
    /// Solid-angle weight $\Delta\Omega$ ($\mathrm{sr}$).
    pub solid_angle: f64,
    /// Projected gas velocity $\mathbf{v} \cdot \hat{\mathbf{n}}$ ($\mathrm{cm\,s^{-1}}$)
    /// at the target cell center.
    pub v_self: f64,
    /// Distance ($\mathrm{cm}$) from the upstream face of the target cell to its center.
    pub self_length_cm: f64,
    /// Index into `boundary_intensities` selecting the incident boundary spectrum.
    pub boundary: usize,
    /// Upstream cell crossings in forward propagation order from the boundary to the target cell.
    pub upstream: Vec<CharacteristicSegment>,
}

/// Evaluates the fixed continuum-plus-boundary mean intensity $J_{\mathrm{cont}}$
/// ($\mathrm{erg\,s^{-1}\,cm^{-2}\,Hz^{-1}\,sr^{-1}}$) at `cell` across all
/// radiative transitions.
///
/// `continuum_by_cell` is laid out cell-major with `n_transitions` entries per cell
/// (empty when `has_continuum` is `false`). Each entry of `boundary_intensities`
/// provides incident specific intensities across all `n_transitions` for the
/// corresponding [`CharacteristicRay::boundary`] index.
#[must_use]
pub fn cell_continuum_mean_intensity(
    cell: usize,
    rays: &[CharacteristicRay],
    continuum_by_cell: &[ContinuumEmissivity],
    has_continuum: bool,
    boundary_intensities: &[&[f64]],
) -> Vec<f64> {
    let n_tr = boundary_intensities.first().map_or(0, |b| b.len());
    if n_tr == 0 {
        return Vec::new();
    }

    if !has_continuum {
        let mut bnd_weights = vec![0.0_f64; boundary_intensities.len()];
        for ray in rays {
            bnd_weights[ray.boundary] += ray.solid_angle / (4.0 * PI);
        }
        return (0..n_tr)
            .map(|itr| {
                bnd_weights
                    .iter()
                    .zip(boundary_intensities)
                    .map(|(&w, bnd)| w * bnd[itr])
                    .sum()
            })
            .collect();
    }

    let mut j_acc = vec![0.0_f64; n_tr];
    let mut ray_i = vec![0.0_f64; n_tr];
    let self_conts = &continuum_by_cell[cell * n_tr..(cell + 1) * n_tr];
    for ray in rays {
        ray_i.copy_from_slice(boundary_intensities[ray.boundary]);
        for seg in &ray.upstream {
            let u_conts = &continuum_by_cell[seg.cell * n_tr..(seg.cell + 1) * n_tr];
            for (i_val, &u_cont) in ray_i.iter_mut().zip(u_conts) {
                let s = u_cont.segment(seg.length_cm);
                *i_val = i_val.mul_add(s.transmission(), s.emitted());
            }
        }
        let w = ray.solid_angle / (4.0 * PI);
        for ((acc, &i_val), &self_cont) in j_acc.iter_mut().zip(&ray_i).zip(self_conts) {
            let s = self_cont.segment(ray.self_length_cm);
            *acc += w * i_val.mul_add(s.transmission(), s.emitted());
        }
    }
    j_acc
}

/// Identifies radiative transitions whose domain-integrated line opacity or
/// emission can depart from the fixed continuum mean intensity beyond $10^{-8}$.
///
/// `cell_max_chord_cm` holds an upper bound on the path length ($\mathrm{cm}$)
/// across each active cell, `line_by_cell` is cell-major with `n_transitions`
/// entries per cell, and `min_j_cont_by_transition` gives the minimum fixed
/// continuum mean intensity across solved cells for each transition.
#[must_use]
pub fn active_nonlocal_transitions(
    n_transitions: usize,
    cell_max_chord_cm: &[f64],
    line_by_cell: &[LineCoefficients],
    min_j_cont_by_transition: &[f64],
) -> Vec<usize> {
    let mut tau_sum = vec![0.0_f64; n_transitions];
    let mut em_sum = vec![0.0_f64; n_transitions];
    for (cell_idx, &chord) in cell_max_chord_cm.iter().enumerate() {
        let row = &line_by_cell[cell_idx * n_transitions..(cell_idx + 1) * n_transitions];
        for (itr, line) in row.iter().enumerate() {
            tau_sum[itr] += line.absorption.abs() * chord;
            em_sum[itr] += line.emissivity.max(0.0) * chord;
        }
    }
    (0..n_transitions)
        .filter(|&itr| {
            let negligible = tau_sum[itr] < NONLOCAL_TRANSITION_CONTINUUM_TOL
                && (em_sum[itr] == 0.0
                    || (min_j_cont_by_transition[itr] > 0.0
                        && em_sum[itr]
                            < NONLOCAL_TRANSITION_CONTINUUM_TOL * min_j_cont_by_transition[itr]));
            !negligible
        })
        .collect()
}

/// Precomputed comoving-frame velocity quadrature grid in units of the local
/// Doppler width $b$ for nonlocal ALI ray sweeps.
///
/// Uses 11 symmetric nodes uniformly spanning $[-3.5, +3.5]$ Doppler widths with
/// Gaussian profile weights $\phi(x_{k}) = e^{-x_{k}^{2}}$ normalized to unit sum.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ComovingVelocityGrid {
    x_nodes: [f64; NONLOCAL_N_VELO],
    profile_weights: [f64; NONLOCAL_N_VELO],
    normalized_weights: [f64; NONLOCAL_N_VELO],
}

impl ComovingVelocityGrid {
    /// Builds the default 11-point symmetric velocity quadrature on $[-3.5, +3.5]\,b$.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn new() -> Self {
        let dv_norm = (2.0 * NONLOCAL_VELO_HALF_SPAN) / (NONLOCAL_N_VELO - 1) as f64;
        let x_nodes: [f64; NONLOCAL_N_VELO] =
            std::array::from_fn(|k| -NONLOCAL_VELO_HALF_SPAN + k as f64 * dv_norm);
        let profile_weights: [f64; NONLOCAL_N_VELO] = x_nodes.map(|x| (-x * x).exp());
        let weight_sum: f64 = profile_weights.iter().sum();
        let normalized_weights: [f64; NONLOCAL_N_VELO] = profile_weights.map(|w| w / weight_sum);
        Self {
            x_nodes,
            profile_weights,
            normalized_weights,
        }
    }
}

impl Default for ComovingVelocityGrid {
    fn default() -> Self {
        Self::new()
    }
}

/// Cell-major radiative medium state shared across solved cells during one
/// nonlocal long-characteristic sweep.
#[derive(Clone, Copy, Debug)]
pub struct NonlocalMedium<'a> {
    /// All radiative transitions of the species being solved.
    pub transitions: &'a [Transition],
    /// Indices into [`Self::transitions`] whose line opacity or emission is
    /// non-negligible (for example from [`active_nonlocal_transitions`]).
    pub active_transitions: &'a [usize],
    /// Thermal-plus-turbulent Doppler width $b$ ($\mathrm{cm\,s^{-1}}$) for each active cell.
    pub doppler_b_by_cell: &'a [f64],
    /// Cell-major continuum emissivity and extinction (`n_cells * transitions.len()`).
    pub continuum_by_cell: &'a [ContinuumEmissivity],
    /// Cell-major line-center emission and absorption (`n_cells * transitions.len()`).
    pub line_by_cell: &'a [LineCoefficients],
    /// Incident boundary specific intensities ($\mathrm{erg\,s^{-1}\,cm^{-2}\,Hz^{-1}\,sr^{-1}}$)
    /// indexed by [`CharacteristicRay::boundary`], each slice of length `transitions.len()`.
    pub boundary_intensities: &'a [&'a [f64]],
    /// Comoving-frame velocity quadrature grid.
    pub velocity_grid: &'a ComovingVelocityGrid,
    /// When `true`, splits the local self-segment via [`diagonal_ali_step`];
    /// when `false`, performs ordinary Lambda iteration.
    pub use_ali: bool,
}

impl NonlocalMedium<'_> {
    /// Traces all incoming `rays` of `cell` across [`Self::active_transitions`],
    /// sharing segment velocity kinematics and continuum steps across transitions
    /// and velocity channels.
    ///
    /// Transitions absent from [`Self::active_transitions`] receive `escape_fraction = 1.0`
    /// and their fixed continuum photon occupation from `j_cont_cell`.
    #[must_use]
    pub fn sweep_cell(
        &self,
        cell: usize,
        rays: &[CharacteristicRay],
        j_cont_cell: &[f64],
    ) -> Vec<AliTransition> {
        let n_tr = self.transitions.len();
        let n_act = self.active_transitions.len();
        let mut ali_list: Vec<AliTransition> = self
            .transitions
            .iter()
            .enumerate()
            .map(|(itr, tr)| AliTransition {
                upper: tr.upper,
                lower: tr.lower,
                einstein_a: tr.einstein_a,
                escape_fraction: 1.0,
                effective_occupation: photon_occupation(tr.frequency_hz, j_cont_cell[itr].max(0.0)),
            })
            .collect();
        if n_act == 0 {
            return ali_list;
        }

        let b_self = self.doppler_b_by_cell[cell];
        let self_conts = &self.continuum_by_cell[cell * n_tr..(cell + 1) * n_tr];
        let self_lines = &self.line_by_cell[cell * n_tr..(cell + 1) * n_tr];
        let mut j_eff_acc = vec![0.0_f64; n_act];
        let mut esc_acc = vec![0.0_f64; n_act];
        let mut ray_i = vec![[0.0_f64; NONLOCAL_N_VELO]; n_act];
        let mut v_gas_buf = [0.0_f64; MAX_NONLOCAL_SUBSTEPS];
        let mut phi_buf = [[0.0_f64; MAX_NONLOCAL_SUBSTEPS]; NONLOCAL_N_VELO];

        for ray in rays {
            let bnd = self.boundary_intensities[ray.boundary];
            for (loc_idx, &itr) in self.active_transitions.iter().enumerate() {
                ray_i[loc_idx] = [bnd[itr]; NONLOCAL_N_VELO];
            }

            let v_labs: [f64; NONLOCAL_N_VELO] =
                self.velocity_grid.x_nodes.map(|x| ray.v_self + x * b_self);

            for seg in &ray.upstream {
                self.advance_upstream_segment(
                    seg,
                    &v_labs,
                    &mut ray_i,
                    &mut v_gas_buf,
                    &mut phi_buf,
                );
            }

            // Local self-segment from upstream face of the target cell to its center.
            let omega_frac = ray.solid_angle / (4.0 * PI);
            for (loc_idx, &itr) in self.active_transitions.iter().enumerate() {
                let self_cont = self_conts[itr];
                let self_line = self_lines[itr];
                let mut ray_j_eff = 0.0_f64;
                let mut ray_esc = 0.0_f64;

                for (k, &intensity) in ray_i[loc_idx].iter().enumerate() {
                    let p_k = self.velocity_grid.profile_weights[k];
                    let (i_eff, esc) = diagonal_ali_step(
                        intensity,
                        self_cont.emissivity,
                        self_cont.extinction,
                        self_line.emissivity * p_k,
                        self_line.absorption * p_k,
                        ray.self_length_cm,
                        self.use_ali,
                    );
                    let w_k = self.velocity_grid.normalized_weights[k];
                    ray_j_eff += w_k * i_eff;
                    ray_esc += w_k * esc;
                }
                j_eff_acc[loc_idx] += omega_frac * ray_j_eff;
                esc_acc[loc_idx] += omega_frac * ray_esc;
            }
        }

        for (loc_idx, &itr) in self.active_transitions.iter().enumerate() {
            let tr = &self.transitions[itr];
            ali_list[itr].escape_fraction = if self.use_ali {
                esc_acc[loc_idx].clamp(0.0, 1.0)
            } else {
                1.0
            };
            ali_list[itr].effective_occupation =
                photon_occupation(tr.frequency_hz, j_eff_acc[loc_idx].max(0.0));
        }

        ali_list
    }

    fn advance_upstream_segment(
        &self,
        seg: &CharacteristicSegment,
        v_labs: &[f64; NONLOCAL_N_VELO],
        ray_i: &mut [[f64; NONLOCAL_N_VELO]],
        v_gas_buf: &mut [f64; MAX_NONLOCAL_SUBSTEPS],
        phi_buf: &mut [[f64; MAX_NONLOCAL_SUBSTEPS]; NONLOCAL_N_VELO],
    ) {
        let n_tr = self.transitions.len();
        let u_idx = seg.cell;
        let u_b = self.doppler_b_by_cell[u_idx];
        let v_lo = seg.v_in.min(seg.v_mid).min(seg.v_out);
        let v_hi = seg.v_in.max(seg.v_mid).max(seg.v_out);
        let support = ANALYTIC_SUPPORT_WIDTHS * u_b;
        let u_conts = &self.continuum_by_cell[u_idx * n_tr..(u_idx + 1) * n_tr];

        let v_lab_min = v_labs[0];
        let v_lab_max = v_labs[NONLOCAL_N_VELO - 1];
        if v_lo - v_lab_max > support || v_lab_min - v_hi > support {
            for (loc_idx, &itr) in self.active_transitions.iter().enumerate() {
                let s = u_conts[itr].segment(seg.length_cm);
                for i_val in &mut ray_i[loc_idx] {
                    *i_val = i_val.mul_add(s.transmission(), s.emitted());
                }
            }
            return;
        }

        let dv_span = (seg.v_out - seg.v_in).abs();
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let n_sub = if dv_span <= 0.5 * u_b {
            1
        } else {
            ((dv_span / (0.5 * u_b)).ceil() as usize).clamp(1, MAX_NONLOCAL_SUBSTEPS)
        };
        #[allow(clippy::cast_precision_loss)]
        let sub_len = seg.length_cm / n_sub as f64;
        let inv_u_b = u_b.recip();

        if n_sub == 1 {
            v_gas_buf[0] = seg.v_mid;
        } else {
            #[allow(clippy::cast_precision_loss)]
            let inv_n = (n_sub as f64).recip();
            for (sub, vg) in v_gas_buf.iter_mut().take(n_sub).enumerate() {
                #[allow(clippy::cast_precision_loss)]
                let frac = (sub as f64 + 0.5) * inv_n;
                *vg = seg.v_in + (seg.v_out - seg.v_in) * frac;
            }
        }

        let mut res_mask = 0_u16;
        for (k, &v_lab) in v_labs.iter().enumerate() {
            let v_dist = (v_lo - v_lab).max(v_lab - v_hi).max(0.0);
            if v_dist <= support {
                res_mask |= 1_u16 << k;
                for sub in 0..n_sub {
                    let offset = (v_lab - v_gas_buf[sub]) * inv_u_b;
                    phi_buf[k][sub] = (-offset * offset).exp();
                }
            }
        }

        let u_lines = &self.line_by_cell[u_idx * n_tr..(u_idx + 1) * n_tr];
        for (loc_idx, &itr) in self.active_transitions.iter().enumerate() {
            let u_cont = u_conts[itr];
            let u_line = u_lines[itr];
            let tau_line_max = u_line.absorption.abs() * seg.length_cm;
            let em_line_max = u_line.emissivity.max(0.0) * seg.length_cm;
            let intensities = &mut ray_i[loc_idx];

            let i_min = intensities.iter().copied().fold(f64::INFINITY, f64::min);
            let ref_scale = i_min + u_cont.emissivity * seg.length_cm;
            let line_negligible = tau_line_max <= NONLOCAL_SEGMENT_LINE_TOL
                && (em_line_max == 0.0
                    || (ref_scale > 0.0 && em_line_max <= NONLOCAL_SEGMENT_LINE_TOL * ref_scale));

            if line_negligible {
                let s = u_cont.segment(seg.length_cm);
                for i_val in intensities.iter_mut() {
                    *i_val = i_val.mul_add(s.transmission(), s.emitted());
                }
                continue;
            }

            let cont_factors = if res_mask == ALL_NONLOCAL_VELO_MASK {
                (1.0, 0.0)
            } else {
                let s = u_cont.segment(seg.length_cm);
                (s.transmission(), s.emitted())
            };

            for (k, i_val) in intensities.iter_mut().enumerate() {
                if (res_mask & (1_u16 << k)) == 0 {
                    *i_val = i_val.mul_add(cont_factors.0, cont_factors.1);
                } else {
                    let mut intensity = *i_val;
                    for &p in &phi_buf[k][..n_sub] {
                        intensity = piecewise_constant_step(
                            intensity,
                            u_cont.emissivity + p * u_line.emissivity,
                            u_cont.extinction + p * u_line.absorption,
                            sub_len,
                        );
                    }
                    *i_val = intensity;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use planetes_ext::physics::photon_occupation;

    use super::{CharacteristicRay, CharacteristicSegment, ComovingVelocityGrid, NonlocalMedium};
    use super::{EmissionLimit, FormalTransferMethod};
    use super::{
        active_nonlocal_transitions, cell_continuum_mean_intensity, diagonal_ali_step,
        mean_transmission, piecewise_constant_step, spherical_quadrature,
    };
    use crate::line::LineCoefficients;
    use crate::radiation::ContinuumEmissivity;
    use crate::species::Transition;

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

    #[test]
    fn spherical_quadrature_integrates_sphere_and_handles_symmetry() {
        for (n_polar, n_az, sym) in [(6, 4, true), (4, 8, false)] {
            let dirs = spherical_quadrature(n_polar, n_az, sym);
            assert_eq!(dirs.len(), n_polar * n_az);
            let total_omega: f64 = dirs.iter().map(|d| d.solid_angle).sum();
            assert!((total_omega - 4.0 * PI).abs() < 1e-13);
            for d in &dirs {
                assert!((d.direction.norm() - 1.0).abs() < 1e-14);
                if sym {
                    assert!(d.direction.y > 0.0);
                }
            }
        }
    }

    #[test]
    fn cell_continuum_mean_intensity_and_active_transition_filter() {
        let rays = vec![
            CharacteristicRay {
                solid_angle: 2.0 * PI,
                v_self: 0.0,
                self_length_cm: 1e13,
                boundary: 0,
                upstream: vec![CharacteristicSegment {
                    cell: 1,
                    length_cm: 2e13,
                    v_in: 0.0,
                    v_mid: 0.0,
                    v_out: 0.0,
                }],
            },
            CharacteristicRay {
                solid_angle: 2.0 * PI,
                v_self: 0.0,
                self_length_cm: 1e13,
                boundary: 1,
                upstream: Vec::new(),
            },
        ];

        // Dust-free limit is the solid-angle-weighted boundary average.
        let j_nodust =
            cell_continuum_mean_intensity(0, &rays, &[], false, &[&[1.0, 2.0], &[3.0, 6.0]]);
        assert!((j_nodust[0] - 2.0).abs() < 1e-14);
        assert!((j_nodust[1] - 4.0).abs() < 1e-14);

        // Isothermal blackbody equilibrium: if boundaries and dust share S = 5.0, J = 5.0.
        let ext = 1e-13;
        let cont = vec![
            ContinuumEmissivity {
                emissivity: 5.0 * ext,
                extinction: ext,
            };
            4
        ];
        let j_iso =
            cell_continuum_mean_intensity(0, &rays, &cont, true, &[&[5.0, 5.0], &[5.0, 5.0]]);
        assert!((j_iso[0] - 5.0).abs() < 1e-14);
        assert!((j_iso[1] - 5.0).abs() < 1e-14);

        // Active transition filter keeps optically significant transition 1 and drops transition 0.
        let lines = vec![
            LineCoefficients {
                emissivity: 0.0,
                absorption: 1e-30,
            },
            LineCoefficients {
                emissivity: 1e-20,
                absorption: 1e-12,
            },
        ];
        let active = active_nonlocal_transitions(2, &[1e13], &lines, &[1.0, 1.0]);
        assert_eq!(active, vec![1]);
    }

    #[test]
    fn nonlocal_medium_sweep_preserves_isothermal_equilibrium_with_velocity_gradient() {
        let freq_hz = 230.538e9;
        let source = 4.2e-15;
        let expected_occ = photon_occupation(freq_hz, source);
        let transitions = [Transition {
            upper: 1,
            lower: 0,
            einstein_a: 6.91e-7,
            frequency_hz: freq_hz,
        }];
        let a_cont = 1e-14;
        let a_line = 2e-13;
        let cont = [
            ContinuumEmissivity {
                emissivity: source * a_cont,
                extinction: a_cont,
            },
            ContinuumEmissivity {
                emissivity: source * a_cont,
                extinction: a_cont,
            },
        ];
        let lines = [
            LineCoefficients {
                emissivity: source * a_line,
                absorption: a_line,
            },
            LineCoefficients {
                emissivity: source * a_line,
                absorption: a_line,
            },
        ];
        let rays = [
            CharacteristicRay {
                solid_angle: 2.0 * PI,
                v_self: 0.0,
                self_length_cm: 1e13,
                boundary: 0,
                upstream: vec![CharacteristicSegment {
                    cell: 1,
                    length_cm: 2e13,
                    v_in: -6e4,
                    v_mid: 0.0,
                    v_out: 6e4,
                }],
            },
            CharacteristicRay {
                solid_angle: 2.0 * PI,
                v_self: 0.0,
                self_length_cm: 1e13,
                boundary: 0,
                upstream: Vec::new(),
            },
        ];
        let bnd = [source];
        let boundaries: [&[f64]; 1] = [&bnd];
        let vgrid = ComovingVelocityGrid::new();
        let doppler_b = [2e4, 2e4];
        let j_cont = [source];

        // Lambda iteration: J_eff = S, escape_fraction = 1.
        let lambda_medium = NonlocalMedium {
            transitions: &transitions,
            active_transitions: &[0],
            doppler_b_by_cell: &doppler_b,
            continuum_by_cell: &cont,
            line_by_cell: &lines,
            boundary_intensities: &boundaries,
            velocity_grid: &vgrid,
            use_ali: false,
        };
        let ali_li = lambda_medium.sweep_cell(0, &rays, &j_cont);
        assert_eq!(ali_li[0].escape_fraction, 1.0);
        assert!(
            (ali_li[0].effective_occupation - expected_occ).abs() < 1e-13 * expected_occ,
            "LI occupation mismatch"
        );

        // Diagonal ALI: J_eff = esc * S => effective_occupation / escape_fraction = occ(S).
        let ali_medium = NonlocalMedium {
            use_ali: true,
            ..lambda_medium
        };
        let ali = ali_medium.sweep_cell(0, &rays, &j_cont);
        assert!(ali[0].escape_fraction > 0.0 && ali[0].escape_fraction < 1.0);
        let implied_occ = ali[0].effective_occupation / ali[0].escape_fraction;
        assert!(
            (implied_occ - expected_occ).abs() < 1e-13 * expected_occ,
            "ALI equilibrium mismatch: implied={implied_occ}, expected={expected_occ}"
        );
    }
}
