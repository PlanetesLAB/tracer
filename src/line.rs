//! Doppler broadening, line opacities and emissivities, profiles, blending,
//! moving-gas ray tracing, and velocity-gradient subdivision.

use std::collections::TryReserveError;
use std::f64::consts::{LN_2, PI};
use std::iter::once;
use std::ops::Range;

use codata::aliases::{C_CGS, H_CGS};
use planetes_ext::physics::doppler_b;
use spectre::database::PartitionError;
use spectre::database::PartitionFunction;
use spectre::database::hitran;
use thiserror::Error;

use crate::radiation::{ContinuumCoefficients, ContinuumSegment};
use crate::transfer::{piecewise_constant_step, transmitted_intensity};

/// Support half-width in Doppler widths for analytic Gaussian skipping
/// ($\exp(-64)\approx1.6\times10^{-28}$).
const ANALYTIC_SUPPORT_WIDTHS: f64 = 8.0;

/// Errors returned by line-profile, blending, and velocity-subdivision routines.
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum LineError {
    #[error("invalid Doppler width {0}")]
    InvalidDopplerWidth(f64),

    #[error("reference line index {reference} is out of range for {count} wavelengths")]
    InvalidReferenceLine { reference: usize, count: usize },

    #[error("blend half-width {0} cm/s must satisfy 0 <= 2 V < c")]
    InvalidBlendHalfWidth(f64),

    #[error("spectrum length ({intensities}) does not match channel grid length ({channels})")]
    ChannelCountMismatch { intensities: usize, channels: usize },

    #[error("direction has zero sampled profile weight on the supplied channel grid")]
    ZeroProfileWeight,

    #[error("invalid velocity span or unsupported subdivision count")]
    InvalidSubdivision,

    #[error(transparent)]
    Partition(#[from] PartitionError),

    #[error(transparent)]
    Allocation(#[from] TryReserveError),
}

/// Gaussian Doppler velocity width $b$ for a profile proportional to $\exp[-(v/b)^2]$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DopplerWidth(f64);

impl DopplerWidth {
    /// Constructs a width from $b$ in $\mathrm{cm\,s^{-1}}$.
    ///
    /// # Errors
    /// Returns [`LineError::InvalidDopplerWidth`] if `b` is not finite and positive.
    pub fn from_b(b: f64) -> Result<Self, LineError> {
        if !(b.is_finite() && b > 0.0) {
            return Err(LineError::InvalidDopplerWidth(b));
        }
        Ok(Self(b))
    }

    /// Constructs a width from the velocity FWHM in $\mathrm{cm\,s^{-1}}$.
    ///
    /// # Errors
    /// See [`Self::from_b`].
    pub fn from_fwhm(fwhm: f64) -> Result<Self, LineError> {
        Self::from_b(fwhm / (2.0 * LN_2.sqrt()))
    }

    /// Combines thermal and microturbulent broadening,
    /// $b^2=2k_\mathrm{B}T/m+b_\mathrm{turb}^2$.
    ///
    /// Temperature is in $\mathrm{K}$, particle mass in $\mathrm{g}$, and
    /// turbulent width in $\mathrm{cm\,s^{-1}}$.
    ///
    /// # Errors
    /// See [`Self::from_b`].
    pub fn from_temperature(
        temperature_k: f64,
        mass_g: f64,
        turbulent_b: f64,
    ) -> Result<Self, LineError> {
        let thermal = doppler_b(temperature_k, mass_g);
        Self::from_b(thermal.hypot(turbulent_b))
    }

    /// Doppler width $b$ in $\mathrm{cm\,s^{-1}}$.
    #[must_use]
    pub const fn b(self) -> f64 {
        self.0
    }

    /// Full width at half maximum in $\mathrm{cm\,s^{-1}}$.
    #[must_use]
    pub fn fwhm(self) -> f64 {
        self.0 * (2.0 * LN_2.sqrt())
    }
}

/// Frequency-specific emission and net absorption coefficients at line center.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LineCoefficients {
    /// $j_{\nu_0}$ in $\mathrm{erg\,s^{-1}\,cm^{-3}\,Hz^{-1}\,sr^{-1}}$.
    pub emissivity: f64,
    /// $\alpha_{\nu_0}$ in $\mathrm{cm^{-1}}$, including stimulated emission.
    pub absorption: f64,
}

/// Line-center absorption cross section per unit population difference,
/// $A_{ul}\lambda^3/(8\pi^{3/2}b)$ in $\mathrm{cm^2}$.
pub(crate) fn absorption_cross_section(
    wavelength_cm: f64,
    einstein_a: f64,
    width: DopplerWidth,
) -> f64 {
    einstein_a * wavelength_cm.powi(3) / (8.0 * PI * PI.sqrt() * width.b())
}

impl LineCoefficients {
    /// Evaluates Gaussian line-center coefficients for arbitrary level populations.
    ///
    /// Supply rest frequency in $\mathrm{Hz}$, spontaneous emission rate in
    /// $\mathrm{s^{-1}}$, upper-to-lower statistical weight ratio $g_u/g_l$,
    /// and level number densities in $\mathrm{cm^{-3}}$. An inverted
    /// transition has negative net absorption.
    #[must_use]
    pub fn from_populations(
        frequency_hz: f64,
        einstein_a: f64,
        weight_ratio: f64,
        upper_density: f64,
        lower_density: f64,
        width: DopplerWidth,
    ) -> Self {
        let wavelength = C_CGS / frequency_hz;
        let emission_per_particle = H_CGS * C_CGS * einstein_a / (4.0 * PI * PI.sqrt() * width.b());
        Self {
            emissivity: emission_per_particle * upper_density,
            absorption: absorption_cross_section(wavelength, einstein_a, width)
                * (weight_ratio * lower_density - upper_density),
        }
    }

    /// Evaluates LTE Gaussian line-center coefficients directly from a HITRAN
    /// transition and tabulated partition function $Q(T)$.
    ///
    /// Supply `temperature_k` in $\mathrm{K}$ and total isotopologue number
    /// density `number_density` in $\mathrm{cm^{-3}}$.
    ///
    /// # Errors
    /// Propagates [`PartitionError`] when `temperature_k` lies outside the
    /// tabulated partition-function domain.
    pub fn from_hitran_lte(
        transition: &hitran::Transition,
        temperature_k: f64,
        partition: &PartitionFunction,
        number_density: f64,
        width: DopplerWidth,
    ) -> Result<Self, LineError> {
        let q = partition.eval(temperature_k)?;
        let c2 = codata::SECOND_RADIATION_CONSTANT_CGS;
        let e_low = transition.lower_energy.as_wavenumber_cm_inv();
        let nu_cm_inv = transition.wavenumber_cm_inv;
        let e_up = e_low + nu_cm_inv;
        let upper_density =
            number_density * (transition.upper_weight / q) * (-c2 * e_up / temperature_k).exp();
        let weighted_lower =
            number_density * (transition.upper_weight / q) * (-c2 * e_low / temperature_k).exp();
        let wavelength = nu_cm_inv.recip();
        let emission_per_particle =
            H_CGS * C_CGS * transition.einstein_a / (4.0 * PI * PI.sqrt() * width.b());
        let stimulated_factor = -(-c2 * nu_cm_inv / temperature_k).exp_m1();
        Ok(Self {
            emissivity: emission_per_particle * upper_density,
            absorption: absorption_cross_section(wavelength, transition.einstein_a, width)
                * weighted_lower
                * stimulated_factor,
        })
    }
}

/// Peak-normalized Doppler profile evaluated analytically or via lookup table.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum DopplerProfile {
    #[default]
    Analytic,
    Tabulated(DopplerProfileTable),
}

/// One symmetric half of a sampled Doppler profile in units of the Doppler width.
#[derive(Clone, Debug, PartialEq)]
pub struct DopplerProfileTable {
    spacing: f64,
    samples: Vec<f64>,
}

/// Specific intensities $I_\nu(\mathbf{n})$ in one direction on a shared channel grid.
#[derive(Clone, Copy, Debug)]
pub struct DirectionalIntensity<'a> {
    /// Projected gas velocity in $\mathrm{cm\,s^{-1}}$, positive toward the observer.
    pub projected_velocity: f64,
    /// Solid angle represented by the spectrum, in steradians.
    pub solid_angle: f64,
    pub intensities: &'a [f64],
}

/// One transition contributing to a velocity-space blend in a single cell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VelocityLineComponent {
    pub center: LineCoefficients,
    pub width: DopplerWidth,
    /// Rest-line velocity offset in $\mathrm{cm\,s^{-1}}$, positive for higher frequencies.
    pub velocity_offset: f64,
}

/// One transition contributing to a frequency-grid blend in a single cell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrequencyLineComponent {
    /// Rest frequency in $\mathrm{Hz}$.
    pub rest_frequency_hz: f64,
    pub center: LineCoefficients,
    pub width: DopplerWidth,
}

/// Transitions whose spectral windows overlap that of one reference line.
#[derive(Clone, Debug, PartialEq)]
pub struct BlendWindow {
    first: usize,
    offsets: Vec<f64>,
    half_width: f64,
}

impl BlendWindow {
    /// Selects the reference line and neighbors with rest-line separation below $2V$.
    ///
    /// Supply rest wavelengths in a common unit in nondecreasing order, a
    /// zero-based reference index, and the velocity half-width $V$ in
    /// $\mathrm{cm\,s^{-1}}$.
    ///
    /// # Errors
    /// Returns [`LineError::InvalidReferenceLine`] or [`LineError::InvalidBlendHalfWidth`].
    pub fn new(wavelengths: &[f64], reference: usize, half_width: f64) -> Result<Self, LineError> {
        if reference >= wavelengths.len() {
            return Err(LineError::InvalidReferenceLine {
                reference,
                count: wavelengths.len(),
            });
        }
        if !(0.0..C_CGS / 2.0).contains(&half_width) {
            return Err(LineError::InvalidBlendHalfWidth(half_width));
        }
        let beta = 2.0 * half_width / C_CGS;
        let limit = ((1.0 + beta) / (1.0 - beta)).sqrt();
        let center = wavelengths[reference];
        let first = wavelengths[..reference].partition_point(|&w| center / w >= limit);
        let after = reference + 1;
        let end = after + wavelengths[after..].partition_point(|&w| w / center < limit);
        let offsets = wavelengths[first..end]
            .iter()
            .map(|w| {
                let ratio_squared = (w / center).powi(2);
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
    ///
    /// For $r=\lambda_i/\lambda_{\rm ref}$, the signed offset is
    /// $c(1-r^2)/(1+r^2)$. Includes both endpoints of $[v-V,v+V]$, with $v$ in
    /// $\mathrm{cm\,s^{-1}}$.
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

impl DopplerProfile {
    /// Builds a lookup table with dimensionless spacing and an exclusive bin limit.
    ///
    /// For $x=(v_{\rm channel}-v_{\rm gas})/b$, bin $\lfloor |x|/\Delta x\rfloor$
    /// is sampled. Bins beyond the limit and samples with $(k\Delta x)^2\ge10$
    /// contribute zero.
    ///
    /// # Errors
    /// Returns [`LineError::Allocation`] if table allocation fails.
    pub fn tabulated(spacing: f64, bins: u32) -> Result<Self, LineError> {
        let mut samples = Vec::new();
        for k in 0..bins {
            let squared = (f64::from(k) * spacing).powi(2);
            if squared >= 10.0 {
                break;
            }
            samples.try_reserve(1)?;
            samples.push((-squared).exp());
        }
        Ok(Self::Tabulated(DopplerProfileTable { spacing, samples }))
    }

    /// Samples line coefficients at one observer velocity.
    ///
    /// Both velocities are in $\mathrm{cm\,s^{-1}}$, positive toward the
    /// observer. For a frequency channel, $v_{\rm channel}=c(\nu-\nu_0)/\nu_0$
    /// to first order. Input coefficients already include line-center normalization.
    #[must_use]
    pub fn coefficients(
        &self,
        center: &LineCoefficients,
        width: DopplerWidth,
        channel_velocity: f64,
        projected_gas_velocity: f64,
    ) -> LineCoefficients {
        let offset = (channel_velocity - projected_gas_velocity) / width.b();
        let factor = self.relative_weight(offset);
        LineCoefficients {
            emissivity: factor * center.emissivity,
            absorption: factor * center.absorption,
        }
    }

    /// Computes the profile- and angle-averaged mean intensity (scattering
    /// integral) $\bar{J}=\frac{1}{4\pi}\oint\mathrm{d}\Omega\int\phi_\nu I_\nu\,\mathrm{d}\nu$.
    ///
    /// Supply $(v_{\rm channel},\Delta v)$ quadrature pairs in
    /// $\mathrm{cm\,s^{-1}}$ with the velocity convention of [`Self::coefficients`].
    /// Each direction's profile is normalized on the supplied channels, and solid
    /// angles sum to $4\pi$ including any symmetry factors.
    ///
    /// # Errors
    /// Returns [`LineError::ChannelCountMismatch`] or [`LineError::ZeroProfileWeight`].
    pub fn scattering_integral(
        &self,
        width: DopplerWidth,
        channels: &[(f64, f64)],
        directions: &[DirectionalIntensity<'_>],
    ) -> Result<f64, LineError> {
        let mut mean = 0.0;
        for direction in directions {
            if direction.intensities.len() != channels.len() {
                return Err(LineError::ChannelCountMismatch {
                    intensities: direction.intensities.len(),
                    channels: channels.len(),
                });
            }
            let (mut weighted_intensity, mut normalization) = (0.0, 0.0);
            for (&(velocity, bandwidth), &intensity) in channels.iter().zip(direction.intensities) {
                let offset = (velocity - direction.projected_velocity) / width.b();
                let weight = bandwidth * self.relative_weight(offset);
                weighted_intensity += weight * intensity;
                normalization += weight;
            }
            if !normalization.is_finite() || normalization <= 0.0 {
                return Err(LineError::ZeroProfileWeight);
            }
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

    /// Sums line emissivity and signed absorption in one observer velocity channel.
    ///
    /// Channel and projected gas velocities are in $\mathrm{cm\,s^{-1}}$,
    /// positive toward the observer. Each profile is centered at
    /// $v_{\rm gas}+\Delta v_i$.
    #[must_use]
    pub fn blended_coefficients(
        &self,
        components: &[VelocityLineComponent],
        channel_velocity: f64,
        projected_gas_velocity: f64,
    ) -> LineCoefficients {
        let mut total = LineCoefficients::default();
        for component in components {
            let line = self.coefficients(
                &component.center,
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
    /// frequency grid in $\mathrm{Hz}$, using each transition's own rest
    /// frequency and Doppler width $\Delta\nu_i=\nu_i b_i/c$.
    ///
    /// Projected gas velocity is in $\mathrm{cm\,s^{-1}}$, positive toward the
    /// observer. Analytic profiles are evaluated within $8\,\Delta\nu_i$ of each
    /// shifted center ($\exp(-64)\approx1.6\times10^{-28}$).
    ///
    /// # Errors
    /// Returns [`LineError::Allocation`] if output allocation fails.
    pub fn blended_coefficients_on_grid(
        &self,
        components: &[FrequencyLineComponent],
        frequencies_hz: &[f64],
        projected_gas_velocity: f64,
    ) -> Result<Vec<LineCoefficients>, LineError> {
        let mut totals = Vec::new();
        totals.try_reserve_exact(frequencies_hz.len())?;
        totals.resize(frequencies_hz.len(), LineCoefficients::default());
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
                    slot.emissivity += factor * component.center.emissivity;
                    slot.absorption += factor * component.center.absorption;
                }
            }
        }
        Ok(totals)
    }
}

impl DopplerProfileTable {
    fn sample(&self, offset: f64) -> f64 {
        // Nonnegative float-to-index cast truncates toward line center; out-of-range saturates to 0.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let bin = (offset.abs() / self.spacing) as usize;
        self.samples.get(bin).copied().unwrap_or_default()
    }
}

/// Uniform segment of a ray through moving gas carrying one isolated line.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineRaySegment {
    pub center: LineCoefficients,
    pub width: DopplerWidth,
    /// Projected gas velocity toward the observer in $\mathrm{cm\,s^{-1}}$.
    pub projected_velocity: f64,
    /// Path length through the segment in $\mathrm{cm}$.
    pub length: f64,
}

/// Traces one isolated line at a single observer velocity from the incident
/// boundary through `segments` in propagation order.
#[must_use]
pub fn trace_isolated_line(
    incident: f64,
    channel_velocity: f64,
    segments: &[LineRaySegment],
    profile: &DopplerProfile,
) -> f64 {
    segments.iter().fold(incident, |intensity, segment| {
        let line = profile.coefficients(
            &segment.center,
            segment.width,
            channel_velocity,
            segment.projected_velocity,
        );
        piecewise_constant_step(intensity, line.emissivity, line.absorption, segment.length)
    })
}

/// Uniform ray segment containing dust continuum and blended line components.
#[derive(Clone, Copy, Debug)]
pub struct BlendedRaySegment<'a> {
    pub components: &'a [VelocityLineComponent],
    pub continuum: ContinuumCoefficients,
    /// Projected gas velocity toward the observer in $\mathrm{cm\,s^{-1}}$.
    pub projected_velocity: f64,
    /// Path length through the segment in $\mathrm{cm}$.
    pub length: f64,
}

/// A blended ray with precomputed continuum transfer for each segment.
/// Reuse across channels that share the same continuum samples.
#[derive(Clone, Debug)]
pub struct BlendedRay<'a> {
    segments: &'a [BlendedRaySegment<'a>],
    continuum: Vec<ContinuumSegment>,
    velocity_bounds: Option<([f64; 2], f64)>,
}

impl<'a> BlendedRay<'a> {
    /// Precomputes dust-only transfer and bounds on the projected line centers
    /// and Doppler widths. Supply segments in propagation order starting at the
    /// incident boundary.
    #[must_use]
    pub fn new(segments: &'a [BlendedRaySegment<'a>]) -> Self {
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

    fn velocity_bounds(segments: &[BlendedRaySegment<'_>]) -> Option<([f64; 2], f64)> {
        let (mut min, mut max, mut max_width) = (f64::INFINITY, f64::NEG_INFINITY, 0.0_f64);
        for segment in segments {
            for component in segment.components {
                let center = segment.projected_velocity + component.velocity_offset;
                min = min.min(center);
                max = max.max(center);
                max_width = max_width.max(component.width.b());
            }
        }
        (max_width > 0.0).then_some(([min, max], max_width))
    }

    /// Returns total emergent specific intensity at one channel velocity in
    /// $\mathrm{cm\,s^{-1}}$.
    ///
    /// Uses precomputed continuum transfer where summed line emissivity and
    /// absorption both vanish, and skips line evaluation outside the profile's
    /// support along the ray ($8\,b$ for analytic profiles, where
    /// $\exp(-64)\approx1.6\times10^{-28}$).
    #[must_use]
    pub fn trace(&self, incident: f64, channel_velocity: f64, profile: &DopplerProfile) -> f64 {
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
/// $\mathrm{cm\,s^{-1}}$.
///
/// Supply segments in propagation order starting at the incident boundary.
/// An empty component list gives dust-only transfer.
#[must_use]
pub fn trace_blended_lines(
    incident: f64,
    channel_velocity: f64,
    segments: &[BlendedRaySegment<'_>],
    profile: &DopplerProfile,
) -> f64 {
    trace_blended_ray(incident, channel_velocity, segments, profile, 1.0, None)
}

/// Returns the mean emergent intensity of two mirror-symmetric rays in one channel.
///
/// Both rays share the incident intensity, segment lengths, dust, and line
/// coefficients. The first uses the supplied projected gas velocities; the
/// second reverses gas velocities while retaining each rest-line offset.
#[must_use]
pub fn trace_mirrored_blended_lines(
    incident: f64,
    channel_velocities: [f64; 2],
    segments: &[BlendedRaySegment<'_>],
    profile: &DopplerProfile,
) -> f64 {
    let [direct, reflected] = channel_velocities;
    let direct = trace_blended_ray(incident, direct, segments, profile, 1.0, None);
    let reflected = trace_blended_ray(incident, reflected, segments, profile, -1.0, None);
    direct.midpoint(reflected)
}

fn trace_blended_ray(
    incident: f64,
    channel_velocity: f64,
    segments: &[BlendedRaySegment<'_>],
    profile: &DopplerProfile,
    velocity_sign: f64,
    blended_ray: Option<&BlendedRay<'_>>,
) -> f64 {
    if let Some(ray) = blended_ray
        && let Some(([min, max], max_width)) = ray.velocity_bounds
    {
        let distance = (min - channel_velocity)
            .max(channel_velocity - max)
            .max(0.0);
        let outside_support = match profile {
            DopplerProfile::Analytic => distance / max_width > ANALYTIC_SUPPORT_WIDTHS,
            DopplerProfile::Tabulated(table) => table.sample(distance / max_width) == 0.0,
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
            piecewise_constant_step(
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

/// Returns the direct stellar intensity reaching the observer in one channel,
/// $I_{\nu,\star}\exp(-\tau_\nu)$, where
/// $\tau_\nu=\sum_k(\alpha_{\rm dust}+\alpha_{\nu,\rm lines})_k\Delta s_k$.
///
/// Foreground emission is excluded. Supply foreground segments and
/// `channel_velocity` in $\mathrm{cm\,s^{-1}}$.
#[must_use]
pub fn transmit_stellar_spectrum(
    incident: f64,
    channel_velocity: f64,
    segments: &[BlendedRaySegment<'_>],
    profile: &DopplerProfile,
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

/// Spatial subdivision strategy selected for a moving-gas ray segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubdivisionMethod {
    /// Single unsplit segment evaluated at its midpoint.
    None,
    /// Equal-length subsegments ([`uniform_velocity_subdivision`]).
    Uniform,
    /// Channel-centered refinement around Doppler resonance ([`resonance_subdivision`]).
    Resonance,
}

impl SubdivisionMethod {
    /// Recommends a subdivision strategy from the velocity span $|\Delta v|$
    /// and local Doppler width $b$ in the same velocity units.
    ///
    /// Selects [`Self::None`] for $|\Delta v|/b\le0.2$, [`Self::Uniform`] for
    /// $0.2<|\Delta v|/b<10$, and [`Self::Resonance`] for $|\Delta v|/b\ge10$.
    /// Callers may construct any variant explicitly.
    #[must_use]
    pub fn select(velocity_span: f64, doppler_b: f64) -> Self {
        let ratio = velocity_span.abs() / doppler_b;
        if ratio <= 0.2 {
            Self::None
        } else if ratio < 10.0 {
            Self::Uniform
        } else {
            Self::Resonance
        }
    }
}

/// Divides a ray segment into equal lengths using the projected velocity span,
/// the narrowest supplied Doppler width, and the velocity resolution of the
/// profile. All velocities are in $\mathrm{cm\,s^{-1}}$ and `length` is in $\mathrm{cm}$.
///
/// Returns `(midpoint_fraction, subsegment_length)` pairs in propagation order.
/// With $D=|v_{\rm exit}-v_{\rm entrance}|$, the width criterion gives
/// $\max(1,\lfloor 5D/b_{\min}\rfloor)$ samples, capped at
/// $1+\lfloor D/\Delta v_{\rm profile}\rfloor$.
///
/// # Errors
/// Returns [`LineError::InvalidSubdivision`] if the computed count is invalid
/// or exceeds $2^{32}-1$.
pub fn uniform_velocity_subdivision(
    length: f64,
    entrance_velocity: f64,
    exit_velocity: f64,
    widths: &[DopplerWidth],
    profile_resolution: f64,
) -> Result<impl Iterator<Item = (f64, f64)> + use<>, LineError> {
    let narrowest = widths.iter().map(|w| w.b()).fold(f64::INFINITY, f64::min);
    let span = (exit_velocity - entrance_velocity).abs();
    let width_steps = (span / narrowest) * 5.0;
    let requested = width_steps.floor().max(1.0);
    let cap = (span / profile_resolution).floor() + 1.0;
    let count = requested.min(cap);
    if !(1.0..=f64::from(u32::MAX)).contains(&count) {
        return Err(LineError::InvalidSubdivision);
    }
    let step = length / count;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let bins = count as u32;
    Ok((0..bins).map(move |i| ((f64::from(i) + 0.5) / count, step)))
}

/// Returns fractional positions along a ray segment for a single observer channel.
///
/// Projected velocity varies linearly between the endpoints, using the same
/// sign convention and units ($\mathrm{cm\,s^{-1}}$) as `channel_velocity`.
/// With $b$ the arithmetic mean of the endpoint Doppler widths, refinement
/// triggers when $|\Delta v|>b/6$, placing samples every $b/5$ within $\pm3b$
/// of resonance clipped to $(0, 1)$ while always retaining both endpoints.
pub fn resonance_subdivision(
    entrance_velocity: f64,
    exit_velocity: f64,
    channel_velocity: f64,
    entrance_width: DopplerWidth,
    exit_width: DopplerWidth,
) -> impl Iterator<Item = f64> {
    let span = exit_velocity - entrance_velocity;
    let width = entrance_width.b().midpoint(exit_width.b());
    let (center, scale) = if span.abs() / width > 1.0 / 6.0 {
        (
            (channel_velocity - entrance_velocity) / span,
            width / span.abs(),
        )
    } else {
        (0.0, 0.0)
    };
    let overlaps = scale > 0.0 && center + 3.0 * scale > 0.0 && center - 3.0 * scale < 1.0;
    let count = if overlaps { 31 } else { 0 };
    let mut previous = 0.0;
    let interior = (0..count).filter_map(move |i| {
        let offset = (f64::from(i) - 15.0) / 5.0;
        let position = offset.mul_add(scale, center);
        if position > previous && position < 1.0 {
            previous = position;
            Some(position)
        } else {
            None
        }
    });
    once(0.0).chain(interior).chain(once(1.0))
}

#[cfg(test)]
mod tests {
    use codata::aliases::C_CGS;
    use planetes_ext::physics::Blackbody;
    use spectre::database::hitran::Transition as HitranTransition;
    use spectre::database::{Energy, PartitionFunction};

    use super::{DopplerProfile, SubdivisionMethod};
    use super::{DopplerWidth, FrequencyLineComponent, LineCoefficients};

    #[test]
    fn frequency_grid_preserves_per_line_doppler_widths() {
        let width = DopplerWidth::from_b(2.0e5).unwrap();
        let nu_red = C_CGS / 16.0e-4;
        let nu_blue = C_CGS / 13.0e-4;
        let components = [
            FrequencyLineComponent {
                rest_frequency_hz: nu_red,
                center: LineCoefficients {
                    emissivity: 1.5,
                    absorption: 0.4,
                },
                width,
            },
            FrequencyLineComponent {
                rest_frequency_hz: nu_blue,
                center: LineCoefficients {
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
        let out = DopplerProfile::Analytic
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
        let components = [FrequencyLineComponent {
            rest_frequency_hz: rest,
            center: LineCoefficients {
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
        let profile = DopplerProfile::tabulated(0.125, 30).unwrap();
        let out = profile
            .blended_coefficients_on_grid(&components, &grid, gas_v)
            .unwrap();
        let expected_mid =
            profile.coefficients(&components[0].center, width, -0.4375 * width.b(), 0.0);
        assert!((out[0].absorption - expected_mid.absorption).abs() < 1e-15);
        assert!((out[1].emissivity - 3.0).abs() < 1e-15);
        assert_eq!(out[2].absorption, 0.0);
    }

    #[test]
    fn hitran_lte_obeys_kirchhoff_law_and_matches_from_populations() {
        let transition = HitranTransition {
            molecule_id: 2,
            isotopologue_id: 1,
            wavenumber_cm_inv: 667.38,
            line_strength: 0.0,
            einstein_a: 1.35,
            gamma_air: 0.0,
            gamma_self: 0.0,
            lower_energy: Energy::from_wavenumber_cm_inv(120.5),
            n_air: 0.0,
            delta_air: 0.0,
            global_upper: String::new(),
            global_lower: String::new(),
            local_upper: String::new(),
            local_lower: String::new(),
            uncertainty_indices: String::new(),
            reference_indices: String::new(),
            line_mixing_flag: ' ',
            upper_weight: 11.0,
            lower_weight: 9.0,
        };
        let partition = PartitionFunction::new(vec![(100.0, 80.0), (500.0, 500.0)]).unwrap();
        let temperature = 300.0;
        let density = 1e10;
        let width = DopplerWidth::from_b(1.5e5).unwrap();
        let coeff =
            LineCoefficients::from_hitran_lte(&transition, temperature, &partition, density, width)
                .unwrap();

        let nu = C_CGS * transition.wavenumber_cm_inv;
        let planck = Blackbody::new(temperature).b_nu(nu);
        let source_fn = coeff.emissivity / coeff.absorption;
        // `codata::SECOND_RADIATION_CONSTANT_CGS` is tabulated to 10 digits, so
        // Kirchhoff's law against `Blackbody::b_nu` (h*c/k) holds to ~1e-9.
        assert!((source_fn - planck).abs() <= 1e-8 * planck);

        let q = partition.eval(temperature).unwrap();
        let c2 = codata::SECOND_RADIATION_CONSTANT_CGS;
        let e_low = transition.lower_energy.as_wavenumber_cm_inv();
        let e_up = e_low + transition.wavenumber_cm_inv;
        let n_u = density * (transition.upper_weight / q) * (-c2 * e_up / temperature).exp();
        let n_l = density * (transition.lower_weight / q) * (-c2 * e_low / temperature).exp();
        let direct = LineCoefficients::from_populations(
            nu,
            transition.einstein_a,
            transition.upper_weight / transition.lower_weight,
            n_u,
            n_l,
            width,
        );
        assert!((coeff.emissivity - direct.emissivity).abs() <= 1e-14 * direct.emissivity);
        assert!((coeff.absorption - direct.absorption).abs() <= 1e-14 * direct.absorption);
    }

    #[test]
    fn subdivision_selector_matches_velocity_gradient_regimes() {
        assert_eq!(SubdivisionMethod::select(0.2, 1.0), SubdivisionMethod::None);
        assert_eq!(
            SubdivisionMethod::select(5.0, 1.0),
            SubdivisionMethod::Uniform
        );
        assert_eq!(
            SubdivisionMethod::select(-12.0, 1.0),
            SubdivisionMethod::Resonance
        );
    }
}
