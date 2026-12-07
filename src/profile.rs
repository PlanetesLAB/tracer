//! Doppler-shifted emission and absorption of isolated and blended Gaussian lines.

use std::f64::consts::PI;
use std::ops::Range;

use anyhow::Result;
use anyhow::ensure;
use codata::aliases::C_CGS;

use crate::continuum::{ContinuumSample, ContinuumSegment};
use crate::line::{DopplerWidth, LineCoefficients};
use crate::transfer::{constant_segment, transmitted_intensity};

/// Support half-width in Doppler widths for analytic Gaussian skipping
/// ($\exp(-64)\approx1.6\times10^{-28}$).
const ANALYTIC_SUPPORT_WIDTHS: f64 = 8.0;

/// Peak-normalized profile evaluated directly or sampled on a uniform grid.
#[derive(Default)]
pub enum GaussianProfile {
    #[default]
    Analytic,
    Tabulated(GaussianTable),
}

/// One symmetric half of a sampled Gaussian in units of the Doppler width.
pub struct GaussianTable {
    spacing: f64,
    samples: Vec<f64>,
}

/// Specific intensities in one direction on the shared channel grid.
pub struct DirectionalSpectrum<'a> {
    /// Projected gas velocity in $\mathrm{cm\,s^{-1}}$, positive toward the observer.
    pub projected_velocity: f64,
    /// Solid angle represented by the spectrum, in steradians.
    pub solid_angle: f64,
    pub intensities: &'a [f64],
}

/// One transition contributing to a blend in a single cell.
pub struct BlendComponent {
    pub centre: LineCoefficients,
    pub width: DopplerWidth,
    /// Rest-line velocity offset in $\mathrm{cm\,s^{-1}}$, positive for higher frequencies.
    pub velocity_offset: f64,
}

/// One transition contributing to a frequency-grid blend in a single cell.
pub struct FrequencyBlendComponent {
    /// Rest frequency in Hz.
    pub rest_frequency_hz: f64,
    pub centre: LineCoefficients,
    pub width: DopplerWidth,
}

/// Transitions whose spectral windows overlap that of one reference line.
pub struct BlendWindow {
    first: usize,
    offsets: Vec<f64>,
    half_width: f64,
}

impl BlendWindow {
    /// Selects the reference line and neighbours with rest-line separation below $2V$.
    /// Supply rest wavelengths in a common unit, in nondecreasing order, a zero-based
    /// reference index, and the velocity half-width $V$ in $\mathrm{cm\,s^{-1}}$.
    ///
    /// # Errors
    ///
    /// Requires a valid index and $0 \leq 2V < c$.
    pub fn new(wavelengths: &[f64], reference: usize, half_width: f64) -> Result<Self> {
        ensure!(
            reference < wavelengths.len(),
            "invalid reference line index"
        );
        ensure!(
            (0.0..C_CGS / 2.0).contains(&half_width),
            "invalid blend half-width"
        );
        let beta = 2.0 * half_width / C_CGS;
        let limit = ((1.0 + beta) / (1.0 - beta)).sqrt();
        let centre = wavelengths[reference];
        let first = wavelengths[..reference].partition_point(|&w| centre / w >= limit);
        let after = reference + 1;
        let end = after + wavelengths[after..].partition_point(|&w| w / centre < limit);
        let offsets = wavelengths[first..end]
            .iter()
            .map(|w| {
                let ratio_squared = (w / centre).powi(2);
                C_CGS * (1.0 - ratio_squared) / (1.0 + ratio_squared)
            })
            .collect();
        Ok(Self {
            first,
            offsets,
            half_width,
        })
    }

    /// Returns the original catalogue range and its aligned rest-line velocity offsets.
    /// For $r=\lambda_i/\lambda_{\rm ref}$, the signed offset is $c(1-r^2)/(1+r^2)$.
    /// Includes both endpoints of $[v-V,v+V]$, with $v$ in $\mathrm{cm\,s^{-1}}$.
    ///
    /// Supply a velocity within the reference window.
    #[must_use]
    pub fn channel_range(&self, velocity: f64) -> (Range<usize>, &[f64]) {
        let start = self
            .offsets
            .partition_point(|&v| v > velocity + self.half_width);
        let end = self
            .offsets
            .partition_point(|&v| v >= velocity - self.half_width);
        (
            self.first + start..self.first + end,
            &self.offsets[start..end],
        )
    }
}

impl GaussianProfile {
    /// Builds a lookup table with dimensionless spacing and an exclusive bin limit.
    /// For $x=(v_{\rm channel}-v_{\rm gas})/b$, use bin $\lfloor |x|/\Delta x\rfloor$.
    /// Bins beyond the limit and samples with $(k\Delta x)^2\ge10$ contribute zero.
    ///
    /// # Errors
    ///
    /// Returns an error if allocation fails.
    pub fn tabulated(spacing: f64, bins: u32) -> Result<Self> {
        let mut samples = Vec::new();
        for k in 0..bins {
            let squared = (f64::from(k) * spacing).powi(2);
            if squared >= 10.0 {
                break;
            }
            samples.try_reserve(1)?;
            samples.push((-squared).exp());
        }
        Ok(Self::Tabulated(GaussianTable { spacing, samples }))
    }

    /// Samples the line coefficients at one observer velocity. Both velocities
    /// are in $\mathrm{cm\,s^{-1}}$, positive toward the observer. For a
    /// frequency channel, $v_{\rm channel}=c(\nu-\nu_0)/\nu_0$ to first order.
    /// The input coefficients already include the line-centre normalization.
    #[must_use]
    pub fn coefficients(
        &self,
        centre: &LineCoefficients,
        width: DopplerWidth,
        channel_velocity: f64,
        projected_gas_velocity: f64,
    ) -> LineCoefficients {
        let offset = (channel_velocity - projected_gas_velocity) / width.b();
        let factor = self.relative_weight(offset);
        LineCoefficients {
            emissivity: factor * centre.emissivity,
            absorption: factor * centre.absorption,
        }
    }

    /// Computes the profile-weighted mean specific intensity over all directions.
    /// Supply $(v_{\rm channel},\Delta v)$ quadrature pairs in $\mathrm{cm\,s^{-1}}$,
    /// with the same velocity convention as [`Self::coefficients`].
    /// Each direction's profile is normalized on the supplied channels.
    /// The solid angles sum to $4\pi$, including any symmetry factors.
    ///
    /// # Errors
    ///
    /// Returns an error if an intensity slice differs in length from the
    /// channel grid or a direction has zero sampled profile weight.
    pub fn mean_intensity(
        &self,
        width: DopplerWidth,
        channels: &[(f64, f64)],
        directions: &[DirectionalSpectrum<'_>],
    ) -> Result<f64> {
        let mut mean = 0.0;
        for direction in directions {
            ensure!(
                direction.intensities.len() == channels.len(),
                "spectrum and channel grid differ in length"
            );
            let (mut weighted_intensity, mut normalization) = (0.0, 0.0);
            for (&(velocity, bandwidth), &intensity) in channels.iter().zip(direction.intensities) {
                let offset = (velocity - direction.projected_velocity) / width.b();
                let weight = bandwidth * self.relative_weight(offset);
                weighted_intensity += weight * intensity;
                normalization += weight;
            }
            ensure!(
                normalization > 0.0,
                "direction has no sampled profile weight"
            );
            mean += (direction.solid_angle / (4.0 * PI)) * (weighted_intensity / normalization);
        }
        Ok(mean)
    }

    fn relative_weight(&self, offset: f64) -> f64 {
        match self {
            Self::Analytic => (-offset.powi(2)).exp(),
            Self::Tabulated(table) => table.sample(offset),
        }
    }

    /// Sums line emissivity and signed absorption in one observer channel.
    /// Channel and projected gas velocities are in $\mathrm{cm\,s^{-1}}$,
    /// positive toward the observer. Each profile is centred at
    /// $v_{\rm gas}+\Delta v_i$. An empty blend contributes zero independently
    /// of the gas velocity.
    #[must_use]
    pub fn blended_coefficients(
        &self,
        components: &[BlendComponent],
        channel_velocity: f64,
        projected_gas_velocity: f64,
    ) -> LineCoefficients {
        let mut total = LineCoefficients {
            emissivity: 0.0,
            absorption: 0.0,
        };
        for component in components {
            let line = self.coefficients(
                &component.centre,
                component.width,
                channel_velocity,
                projected_gas_velocity + component.velocity_offset,
            );
            total.emissivity += line.emissivity;
            total.absorption += line.absorption;
        }
        total
    }

    /// Accumulates blended line emissivity and signed absorption on an ascending
    /// frequency grid in Hz, using each transition's own rest frequency and
    /// Doppler width $\Delta\nu_i=\nu_i b_i/c$.
    ///
    /// Projected gas velocity is in $\mathrm{cm\,s^{-1}}$, positive toward the
    /// observer. Analytic profiles are evaluated within $8\,\Delta\nu_i$ of each
    /// shifted centre ($\exp(-64)\approx1.6\times10^{-28}$).
    ///
    /// # Errors
    ///
    /// Returns an error if allocation fails.
    pub fn blended_coefficients_on_grid(
        &self,
        components: &[FrequencyBlendComponent],
        frequencies_hz: &[f64],
        projected_gas_velocity: f64,
    ) -> Result<Vec<LineCoefficients>> {
        let mut totals = Vec::new();
        totals.try_reserve_exact(frequencies_hz.len())?;
        totals.resize_with(frequencies_hz.len(), || LineCoefficients {
            emissivity: 0.0,
            absorption: 0.0,
        });
        if frequencies_hz.is_empty() {
            return Ok(totals);
        }
        let shift = 1.0 + projected_gas_velocity / C_CGS;
        let support_widths = match self {
            Self::Analytic => ANALYTIC_SUPPORT_WIDTHS,
            Self::Tabulated(table) => {
                #[allow(clippy::cast_precision_loss)]
                let count = table.samples.len() as f64;
                count * table.spacing
            }
        };
        for component in components {
            let delta_nu = component.rest_frequency_hz * (component.width.b() / C_CGS);
            let shifted = component.rest_frequency_hz * shift;
            let half_span = support_widths * delta_nu;
            let lower = frequencies_hz.partition_point(|&nu| nu < shifted - half_span);
            let upper =
                lower + frequencies_hz[lower..].partition_point(|&nu| nu <= shifted + half_span);
            for (slot, &nu) in totals[lower..upper]
                .iter_mut()
                .zip(&frequencies_hz[lower..upper])
            {
                let factor = self.relative_weight((nu - shifted) / delta_nu);
                if factor > 0.0 {
                    slot.emissivity += factor * component.centre.emissivity;
                    slot.absorption += factor * component.centre.absorption;
                }
            }
        }
        Ok(totals)
    }
}

impl GaussianTable {
    fn sample(&self, offset: f64) -> f64 {
        // A nonnegative float-to-index cast truncates toward line centre.
        // Out-of-range offsets saturate and the bounds check returns zero.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let bin = (offset.abs() / self.spacing) as usize;
        self.samples.get(bin).copied().unwrap_or_default()
    }
}

/// Uniform segment of a ray through gas carrying a single line.
pub struct MovingLineSegment {
    pub centre: LineCoefficients,
    pub width: DopplerWidth,
    /// Projected gas velocity toward the observer in $\mathrm{cm\,s^{-1}}$.
    pub projected_velocity: f64,
    /// Path length through the segment in cm.
    pub length: f64,
}

/// Traces one isolated line at a single observer velocity, from the incident
/// boundary through the segments in propagation order. The returned specific
/// intensity has the same units as the incident intensity.
#[must_use]
pub fn trace_isolated_line(
    incident: f64,
    channel_velocity: f64,
    segments: &[MovingLineSegment],
    profile: &GaussianProfile,
) -> f64 {
    segments.iter().fold(incident, |intensity, segment| {
        let line = profile.coefficients(
            &segment.centre,
            segment.width,
            channel_velocity,
            segment.projected_velocity,
        );
        constant_segment(intensity, line.emissivity, line.absorption, segment.length)
    })
}

/// Uniform ray segment containing dust and the selected line components.
pub struct BlendedLineSegment<'a> {
    pub components: &'a [BlendComponent],
    pub continuum: ContinuumSample,
    /// Projected gas velocity toward the observer in $\mathrm{cm\,s^{-1}}$.
    pub projected_velocity: f64,
    /// Path length through the segment in $\mathrm{cm}$.
    pub length: f64,
}

/// A blended ray with precomputed continuum transfer for each segment.
/// Reuse it across channels that share the same continuum samples.
pub struct BlendedRay<'a> {
    segments: &'a [BlendedLineSegment<'a>],
    continuum: Vec<ContinuumSegment>,
    velocity_bounds: Option<([f64; 2], f64)>,
}

impl<'a> BlendedRay<'a> {
    /// Precomputes dust-only transfer and bounds on the projected line centres
    /// and Doppler widths. Supply segments in propagation order, starting at
    /// the incident boundary.
    #[must_use]
    pub fn new(segments: &'a [BlendedLineSegment<'a>]) -> Self {
        let continuum = segments
            .iter()
            .map(|segment| ContinuumSegment::new(segment.continuum, segment.length))
            .collect();
        Self {
            segments,
            continuum,
            velocity_bounds: Self::velocity_bounds(segments),
        }
    }

    fn velocity_bounds(segments: &[BlendedLineSegment<'_>]) -> Option<([f64; 2], f64)> {
        let (mut min, mut max, mut max_width) = (f64::INFINITY, f64::NEG_INFINITY, 0.0_f64);
        for segment in segments {
            for component in segment.components {
                let centre = segment.projected_velocity + component.velocity_offset;
                min = min.min(centre);
                max = max.max(centre);
                max_width = max_width.max(component.width.b());
            }
        }
        (max_width > 0.0).then_some(([min, max], max_width))
    }

    /// Returns total emergent specific intensity at one channel velocity in
    /// $\mathrm{cm\,s^{-1}}$. Uses precomputed continuum transfer where the summed
    /// line emissivity and absorption both vanish. Skips line evaluation
    /// outside the profile's support along the ray ($8\,b$ for analytic
    /// profiles, where $\exp(-64)\approx1.6\times10^{-28}$).
    #[must_use]
    pub fn trace(&self, incident: f64, channel_velocity: f64, profile: &GaussianProfile) -> f64 {
        trace_blended_ray(
            incident,
            channel_velocity,
            self.segments,
            profile,
            1.0,
            Some(self),
        )
    }
}

/// Returns total emergent specific intensity at one channel velocity in
/// $\mathrm{cm\,s^{-1}}$. Supply segments in propagation order, starting at
/// the incident boundary. An empty component list gives dust-only transfer.
#[must_use]
pub fn trace_blended_lines(
    incident: f64,
    channel_velocity: f64,
    segments: &[BlendedLineSegment<'_>],
    profile: &GaussianProfile,
) -> f64 {
    trace_blended_ray(incident, channel_velocity, segments, profile, 1.0, None)
}

/// Returns the mean emergent intensity of two mirror-symmetric rays in one channel.
/// The rays share the incident intensity, segment lengths, dust, and line
/// coefficients. The first sample uses the supplied projected gas velocities.
/// The second reverses the gas velocities and retains each rest-line offset.
/// Supply both velocity samples in $\mathrm{cm\,s^{-1}}$ within the same
/// nominal channel and the segments in propagation order.
#[must_use]
pub fn trace_mirrored_blended_lines(
    incident: f64,
    channel_velocities: [f64; 2],
    segments: &[BlendedLineSegment<'_>],
    profile: &GaussianProfile,
) -> f64 {
    let [direct, reflected] = channel_velocities;
    let direct = trace_blended_ray(incident, direct, segments, profile, 1.0, None);
    let reflected = trace_blended_ray(incident, reflected, segments, profile, -1.0, None);
    direct.midpoint(reflected)
}

fn trace_blended_ray(
    incident: f64,
    channel_velocity: f64,
    segments: &[BlendedLineSegment<'_>],
    profile: &GaussianProfile,
    velocity_sign: f64,
    blended_ray: Option<&BlendedRay<'_>>,
) -> f64 {
    if let Some(ray) = blended_ray
        && let Some(([min, max], max_width)) = ray.velocity_bounds
    {
        // Bound the normalized offset before profile lookup to preserve the support edge.
        let distance = (min - channel_velocity)
            .max(channel_velocity - max)
            .max(0.0);
        let outside_support = match profile {
            GaussianProfile::Analytic => distance / max_width > ANALYTIC_SUPPORT_WIDTHS,
            GaussianProfile::Tabulated(table) => table.sample(distance / max_width) == 0.0,
        };
        if outside_support {
            return ray
                .continuum
                .iter()
                .fold(incident, |intensity, segment| segment.advance(intensity));
        }
    }
    let mut intensity = incident;
    for (index, segment) in segments.iter().enumerate() {
        let dust = segment.continuum;
        let line = profile.blended_coefficients(
            segment.components,
            channel_velocity,
            velocity_sign * segment.projected_velocity,
        );
        intensity = if let Some(ray) = blended_ray
            && line.emissivity == 0.0
            && line.absorption == 0.0
        {
            ray.continuum[index].advance(intensity)
        } else {
            constant_segment(
                intensity,
                dust.extinction
                    .mul_add(dust.source_function, line.emissivity),
                dust.extinction + line.absorption,
                segment.length,
            )
        };
    }
    intensity
}

/// Returns the direct stellar intensity reaching the observer in one channel.
/// Supply foreground segments and a channel velocity in $\mathrm{cm\,s^{-1}}$.
/// The result is $I_{\nu,\star}\exp(-\tau_\nu)$, where
/// $\tau_\nu=\sum_k(\alpha_{\rm dust}+\alpha_{\nu,\rm lines})_k\Delta s_k$.
/// Foreground emission is excluded.
#[must_use]
pub fn transmit_stellar_spectrum(
    incident: f64,
    channel_velocity: f64,
    segments: &[BlendedLineSegment<'_>],
    profile: &GaussianProfile,
) -> f64 {
    let mut tau = 0.0;
    for segment in segments {
        let dust = segment.continuum.extinction;
        let line = profile.blended_coefficients(
            segment.components,
            channel_velocity,
            segment.projected_velocity,
        );
        let absorption = dust + line.absorption;
        tau = absorption.mul_add(segment.length, tau);
    }
    transmitted_intensity(incident, tau)
}

#[cfg(test)]
mod tests {
    use codata::aliases::C_CGS;

    use crate::line::{DopplerWidth, LineCoefficients};
    use crate::profile::{FrequencyBlendComponent, GaussianProfile};

    #[test]
    fn frequency_grid_preserves_per_line_doppler_widths() {
        let width = DopplerWidth::from_b(2.0e5).unwrap();
        let nu_red = C_CGS / 16.0e-4;
        let nu_blue = C_CGS / 13.0e-4;
        let components = [
            FrequencyBlendComponent {
                rest_frequency_hz: nu_red,
                centre: LineCoefficients {
                    emissivity: 1.5,
                    absorption: 0.4,
                },
                width,
            },
            FrequencyBlendComponent {
                rest_frequency_hz: nu_blue,
                centre: LineCoefficients {
                    emissivity: 2.5,
                    absorption: 0.8,
                },
                width,
            },
        ];
        let dnu_red = nu_red * (width.b() / C_CGS);
        let dnu_blue = nu_blue * (width.b() / C_CGS);
        let grid = [
            nu_red - dnu_red,
            nu_red,
            nu_red + 0.5 * dnu_red,
            nu_blue - dnu_blue,
            nu_blue,
            nu_blue + 0.5 * dnu_blue,
        ];
        let out = GaussianProfile::Analytic
            .blended_coefficients_on_grid(&components, &grid, 0.0)
            .unwrap();
        assert!((out[0].absorption - 0.4 * (-1.0_f64).exp()).abs() < 1e-10);
        assert!((out[1].emissivity - 1.5).abs() < 1e-15);
        assert!((out[2].absorption - 0.4 * (-0.25_f64).exp()).abs() < 1e-10);
        assert!((out[3].absorption - 0.8 * (-1.0_f64).exp()).abs() < 1e-10);
        assert!((out[4].emissivity - 2.5).abs() < 1e-15);
        assert!((out[5].absorption - 0.8 * (-0.25_f64).exp()).abs() < 1e-10);
    }

    #[test]
    fn frequency_grid_shifts_with_gas_velocity_and_supports_tabulated_profile() {
        let width = DopplerWidth::from_b(1.0e5).unwrap();
        let rest = 2.0e13;
        let gas_v = 3.0e5;
        let shifted = rest * (1.0 + gas_v / C_CGS);
        let delta_nu = rest * (width.b() / C_CGS);
        let components = [FrequencyBlendComponent {
            rest_frequency_hz: rest,
            centre: LineCoefficients {
                emissivity: 3.0,
                absorption: 1.2,
            },
            width,
        }];
        let grid = [
            shifted - 0.4375 * delta_nu,
            shifted,
            shifted + 5.0 * delta_nu,
        ];
        let profile = GaussianProfile::tabulated(0.125, 30).unwrap();
        let out = profile
            .blended_coefficients_on_grid(&components, &grid, gas_v)
            .unwrap();
        let expected_mid =
            profile.coefficients(&components[0].centre, width, -0.4375 * width.b(), 0.0);
        assert!((out[0].absorption - expected_mid.absorption).abs() < 1e-15);
        assert!((out[1].emissivity - 3.0).abs() < 1e-15);
        assert_eq!(out[2].absorption, 0.0);
    }
}
