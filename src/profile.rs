//! Doppler-shifted emission and absorption of isolated and blended Gaussian lines.

use std::ops::Range;

use anyhow::Result;
use anyhow::ensure;
use codata::aliases::C_CGS;

use crate::continuum::{ContinuumSample, ContinuumSegment};
use crate::line::{DopplerWidth, LineCoefficients};
use crate::transfer::{constant_segment, transmitted_intensity};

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

/// One transition contributing to a blend in a single cell.
pub struct BlendComponent {
    pub centre: LineCoefficients,
    pub width: DopplerWidth,
    /// Rest-line velocity offset in $\mathrm{cm\,s^{-1}}$, positive for higher frequencies.
    pub velocity_offset: f64,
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
    /// Requires positive finite wavelengths, a valid index, and $0 \leq 2V < c$.
    pub fn new(wavelengths: &[f64], reference: usize, half_width: f64) -> Result<Self> {
        ensure!(
            reference < wavelengths.len(),
            "invalid reference line index"
        );
        ensure!(
            wavelengths.iter().all(|w| w.is_finite() && *w > 0.0) && wavelengths.is_sorted(),
            "expected positive finite wavelengths in nondecreasing order"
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
    /// # Errors
    ///
    /// Requires a channel velocity within the reference window $[-V,V]$.
    pub fn channel_range(&self, velocity: f64) -> Result<(Range<usize>, &[f64])> {
        ensure!(
            velocity.abs() <= self.half_width,
            "channel outside blend window"
        );
        let start = self
            .offsets
            .partition_point(|&v| v > velocity + self.half_width);
        let end = self
            .offsets
            .partition_point(|&v| v >= velocity - self.half_width);
        Ok((
            self.first + start..self.first + end,
            &self.offsets[start..end],
        ))
    }
}

impl GaussianProfile {
    /// Builds a lookup table with dimensionless spacing and an exclusive bin limit.
    /// For $x=(v_{\rm channel}-v_{\rm gas})/b$, use bin $\lfloor |x|/\Delta x\rfloor$.
    /// Bins beyond the limit and samples with $(k\Delta x)^2\ge10$ contribute zero.
    ///
    /// # Errors
    ///
    /// Requires positive finite spacing, at least one bin, and sufficient storage.
    pub fn tabulated(spacing: f64, bins: u32) -> Result<Self> {
        ensure!(
            spacing.is_finite() && spacing > 0.0 && bins > 0,
            "invalid Gaussian table grid"
        );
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
    ///
    /// # Errors
    ///
    /// Requires finite velocities and coefficients and nonnegative emissivity.
    pub fn coefficients(
        &self,
        centre: &LineCoefficients,
        width: DopplerWidth,
        channel_velocity: f64,
        projected_gas_velocity: f64,
    ) -> Result<LineCoefficients> {
        ensure!(
            channel_velocity.is_finite() && projected_gas_velocity.is_finite(),
            "invalid line velocity"
        );
        centre.validate()?;
        let offset = (channel_velocity - projected_gas_velocity) / width.b();
        let factor = match self {
            Self::Analytic => (-offset.powi(2)).exp(),
            Self::Tabulated(table) => table.sample(offset),
        };
        Ok(LineCoefficients {
            emissivity: factor * centre.emissivity,
            absorption: factor * centre.absorption,
        })
    }

    /// Sums line emissivity and signed absorption in one observer channel.
    /// Channel and projected gas velocities are in $\mathrm{cm\,s^{-1}}$,
    /// positive toward the observer. Each profile is centred at
    /// $v_{\rm gas}+\Delta v_i$. An empty blend contributes zero to both sums.
    ///
    /// # Errors
    ///
    /// Requires finite velocities and sums and valid line-centre coefficients.
    pub fn blended_coefficients(
        &self,
        components: &[BlendComponent],
        channel_velocity: f64,
        projected_gas_velocity: f64,
    ) -> Result<LineCoefficients> {
        ensure!(
            channel_velocity.is_finite() && projected_gas_velocity.is_finite(),
            "invalid line velocity"
        );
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
            )?;
            total.emissivity += line.emissivity;
            total.absorption += line.absorption;
        }
        ensure!(
            total.emissivity.is_finite() && total.absorption.is_finite(),
            "nonfinite blended line coefficients"
        );
        Ok(total)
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
///
/// # Errors
///
/// Requires finite channel velocity and nonnegative finite incident intensity.
/// Propagates errors from profile sampling and segment transfer.
pub fn trace_isolated_line(
    incident: f64,
    channel_velocity: f64,
    segments: &[MovingLineSegment],
    profile: &GaussianProfile,
) -> Result<f64> {
    ensure!(
        channel_velocity.is_finite() && incident.is_finite() && incident >= 0.0,
        "invalid channel velocity or incident intensity"
    );
    segments.iter().try_fold(incident, |intensity, segment| {
        let line = profile.coefficients(
            &segment.centre,
            segment.width,
            channel_velocity,
            segment.projected_velocity,
        )?;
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
    ///
    /// # Errors
    ///
    /// Requires valid continuum samples and nonnegative finite lengths.
    pub fn new(segments: &'a [BlendedLineSegment<'a>]) -> Result<Self> {
        let continuum = segments
            .iter()
            .map(|segment| ContinuumSegment::new(segment.continuum, segment.length))
            .collect::<Result<_>>()?;
        Ok(Self {
            segments,
            continuum,
            velocity_bounds: Self::velocity_bounds(segments),
        })
    }

    fn velocity_bounds(segments: &[BlendedLineSegment<'_>]) -> Option<([f64; 2], f64)> {
        let (mut min, mut max, mut max_width) = (f64::INFINITY, f64::NEG_INFINITY, 0.0_f64);
        for segment in segments {
            if !segment.projected_velocity.is_finite() {
                return None;
            }
            for component in segment.components {
                let centre = segment.projected_velocity + component.velocity_offset;
                if !centre.is_finite() || component.centre.validate().is_err() {
                    return None;
                }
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
    /// outside the tabulated profile's support along the ray.
    ///
    /// # Errors
    ///
    /// Requires finite channel and gas velocities, a nonnegative finite
    /// incident intensity, valid line components, and representable transfer.
    pub fn trace(
        &self,
        incident: f64,
        channel_velocity: f64,
        profile: &GaussianProfile,
    ) -> Result<f64> {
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
///
/// # Errors
///
/// Requires finite channel velocity, nonnegative finite incident intensity,
/// and valid continuum, line, and segment inputs.
pub fn trace_blended_lines(
    incident: f64,
    channel_velocity: f64,
    segments: &[BlendedLineSegment<'_>],
    profile: &GaussianProfile,
) -> Result<f64> {
    trace_blended_ray(incident, channel_velocity, segments, profile, 1.0, None)
}

/// Returns the mean emergent intensity of two mirror-symmetric rays in one channel.
/// The rays share the incident intensity, segment lengths, dust, and line
/// coefficients. The first sample uses the supplied projected gas velocities.
/// The second reverses the gas velocities and retains each rest-line offset.
/// Supply both velocity samples in $\mathrm{cm\,s^{-1}}$ within the same
/// nominal channel and the segments in propagation order.
///
/// # Errors
///
/// Propagates the input and transfer errors of [trace_blended_lines] for either ray.
pub fn trace_mirrored_blended_lines(
    incident: f64,
    channel_velocities: [f64; 2],
    segments: &[BlendedLineSegment<'_>],
    profile: &GaussianProfile,
) -> Result<f64> {
    let [direct, reflected] = channel_velocities;
    let direct = trace_blended_ray(incident, direct, segments, profile, 1.0, None)?;
    let reflected = trace_blended_ray(incident, reflected, segments, profile, -1.0, None)?;
    Ok(direct.midpoint(reflected))
}

fn trace_blended_ray(
    incident: f64,
    channel_velocity: f64,
    segments: &[BlendedLineSegment<'_>],
    profile: &GaussianProfile,
    velocity_sign: f64,
    blended_ray: Option<&BlendedRay<'_>>,
) -> Result<f64> {
    ensure!(
        channel_velocity.is_finite() && incident.is_finite() && incident >= 0.0,
        "invalid channel velocity or incident intensity"
    );
    if let Some(ray) = blended_ray
        && let GaussianProfile::Tabulated(table) = profile
        && let Some(([min, max], max_width)) = ray.velocity_bounds
    {
        // Bound the normalized offset before binning to preserve the lookup's support edge.
        let distance = (min - channel_velocity)
            .max(channel_velocity - max)
            .max(0.0);
        if table.sample(distance / max_width) == 0.0 {
            return ray
                .continuum
                .iter()
                .try_fold(incident, |intensity, segment| segment.advance(intensity));
        }
    }
    let mut intensity = incident;
    for (index, segment) in segments.iter().enumerate() {
        let dust = segment.continuum;
        if blended_ray.is_none() {
            dust.validate()?;
        }
        let line = profile.blended_coefficients(
            segment.components,
            channel_velocity,
            velocity_sign * segment.projected_velocity,
        )?;
        intensity = if let Some(ray) = blended_ray
            && line.emissivity == 0.0
            && line.absorption == 0.0
        {
            ray.continuum[index].advance(intensity)?
        } else {
            constant_segment(
                intensity,
                dust.extinction
                    .mul_add(dust.source_function, line.emissivity),
                dust.extinction + line.absorption,
                segment.length,
            )?
        };
    }
    Ok(intensity)
}

/// Returns the direct stellar intensity reaching the observer in one channel.
/// Supply foreground segments and a channel velocity in $\mathrm{cm\,s^{-1}}$.
/// The result is $I_{\nu,\star}\exp(-\tau_\nu)$, where
/// $\tau_\nu=\sum_k(\alpha_{\rm dust}+\alpha_{\nu,\rm lines})_k\Delta s_k$.
/// Foreground emission is excluded.
///
/// # Errors
///
/// Requires nonnegative finite incident intensity, dust extinction and segment
/// lengths, finite velocities, valid blend components and representable output.
pub fn transmit_stellar_spectrum(
    incident: f64,
    channel_velocity: f64,
    segments: &[BlendedLineSegment<'_>],
    profile: &GaussianProfile,
) -> Result<f64> {
    ensure!(
        channel_velocity.is_finite() && incident.is_finite() && incident >= 0.0,
        "invalid channel velocity or incident intensity"
    );
    let mut tau = 0.0;
    for segment in segments {
        let dust = segment.continuum.extinction;
        ensure!(
            dust.is_finite() && dust >= 0.0 && segment.length.is_finite() && segment.length >= 0.0,
            "invalid dust extinction or segment length"
        );
        let line = profile.blended_coefficients(
            segment.components,
            channel_velocity,
            segment.projected_velocity,
        )?;
        let absorption = dust + line.absorption;
        ensure!(absorption.is_finite(), "nonfinite total absorption");
        tau = absorption.mul_add(segment.length, tau);
    }
    let transmitted = transmitted_intensity(incident, tau);
    ensure!(transmitted.is_finite(), "unrepresentable stellar intensity");
    Ok(transmitted)
}
