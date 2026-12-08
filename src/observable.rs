//! Homogeneous-slab line diagnostics, channel maps, passband sampling, and
//! unresolved flux density.

use std::collections::TryReserveError;
use std::f64::consts::PI;

use codata::aliases::{C_CGS, H_CGS, K_CGS};
use planetes_ext::types::RMatrix;
use thiserror::Error;

use crate::line::{DopplerWidth, LineCoefficients};
use crate::transfer::mean_transmission;

/// Errors returned by observable-synthesis and channel-map routines.
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum ObservableError {
    #[error("a frequency passband requires at least 2 points, got {0}")]
    TooFewPassbandPoints(u32),

    #[error("channel map dimensions ({width} x {height}) overflow")]
    DimensionsOverflow { width: usize, height: usize },

    #[error("pixel ({x}, {y}) is outside the channel map")]
    PixelOutOfBounds { x: usize, y: usize },

    #[error("unrepresentable non-finite pixel intensity")]
    UnrepresentablePixelIntensity,

    #[error(transparent)]
    Allocation(#[from] TryReserveError),
}

/// Returns ascending frequency samples and their common integration weight in $\mathrm{Hz}$.
///
/// The samples span $\nu_0 \pm \nu_0 V/c$ using the first-order Doppler
/// relation, where $V$ is the velocity half-width in $\mathrm{cm\,s^{-1}}$.
/// Both endpoints are included and receive the same weight as interior samples.
///
/// # Errors
/// Returns [`ObservableError::TooFewPassbandPoints`] when `points < 2`, or
/// [`ObservableError::Allocation`] if allocation fails.
pub fn frequency_passband(
    rest_frequency_hz: f64,
    velocity_half_width_cm_s: f64,
    points: u32,
) -> Result<(Vec<f64>, f64), ObservableError> {
    if points < 2 {
        return Err(ObservableError::TooFewPassbandPoints(points));
    }
    let half_intervals = 0.5 * f64::from(points - 1);
    let half_span = rest_frequency_hz * (velocity_half_width_cm_s / C_CGS);
    let weight = half_span / half_intervals;
    let count = usize::try_from(points).map_err(|_| ObservableError::DimensionsOverflow {
        width: usize::MAX,
        height: 1,
    })?;
    let mut frequencies = Vec::new();
    frequencies.try_reserve_exact(count)?;
    for i in 0..points {
        let frequency = (f64::from(i) - half_intervals).mul_add(weight, rest_frequency_hz);
        frequencies.push(frequency);
    }
    Ok((frequencies, weight))
}

/// Maps a unit uniform draw $u\in[0,1)$ to $v_{\rm center}+(u-1/2)\Delta v$.
///
/// The center, full channel width $\Delta v$, and result are in
/// $\mathrm{cm\,s^{-1}}$. Use the same sampled velocity along the entire ray.
#[must_use]
pub fn sample_channel_velocity(center_cm_s: f64, width_cm_s: f64, unit_sample: f64) -> f64 {
    (unit_sample - 0.5).mul_add(width_cm_s, center_cm_s)
}

/// Integrates one observer channel, $F_\nu=\sum_i I_{\nu,i}A_i/d^2$.
///
/// Each ray supplies its emergent specific intensity in
/// $\mathrm{erg\,s^{-1}\,cm^{-2}\,Hz^{-1}\,sr^{-1}}$ and effective projected
/// area in $\mathrm{cm^2}$, in that order. Supply distance in $\mathrm{cm}$.
/// The result is in $\mathrm{erg\,s^{-1}\,cm^{-2}\,Hz^{-1}}$.
#[must_use]
pub fn flux_density(rays: &[(f64, f64)], distance_cm: f64) -> f64 {
    integrate_flux_density(rays.iter().copied(), distance_cm)
}

fn integrate_flux_density(samples: impl Iterator<Item = (f64, f64)>, distance_cm: f64) -> f64 {
    samples
        .map(|(intensity, area)| intensity * area / distance_cm / distance_cm)
        .sum()
}

/// One observer velocity or frequency channel on a rectangular sky grid of
/// equal projected pixel areas.
#[derive(Clone, Debug, PartialEq)]
pub struct ChannelMap {
    intensities: RMatrix,
    pixel_area_cm2: f64,
}

impl ChannelMap {
    /// Creates a zero-intensity channel map with shape `[width, height]` and
    /// pixel area in $\mathrm{cm^2}$.
    ///
    /// # Errors
    /// Returns [`ObservableError::DimensionsOverflow`] or
    /// [`ObservableError::Allocation`].
    pub fn new([width, height]: [usize; 2], pixel_area_cm2: f64) -> Result<Self, ObservableError> {
        let size = width
            .checked_mul(height)
            .ok_or(ObservableError::DimensionsOverflow { width, height })?;
        let mut pixels = Vec::new();
        pixels.try_reserve_exact(size)?;
        pixels.resize(size, 0.0);
        let intensities = RMatrix::from_shape_vec((height, width), pixels)
            .map_err(|_| ObservableError::DimensionsOverflow { width, height })?;
        Ok(Self {
            intensities,
            pixel_area_cm2,
        })
    }

    /// Adds a ray to the zero-based pixel `[x, y]`.
    ///
    /// Supply specific intensity (signed intensities are supported for
    /// continuum- or background-subtracted maps) and the effective projected
    /// area inside that pixel in $\mathrm{cm^2}$. The contribution to the pixel
    /// mean is $I_\nu A_{\rm ray}/A_{\rm pixel}$.
    ///
    /// # Errors
    /// Returns [`ObservableError::PixelOutOfBounds`] or
    /// [`ObservableError::UnrepresentablePixelIntensity`].
    pub fn add_ray(
        &mut self,
        [x, y]: [usize; 2],
        intensity: f64,
        area_cm2: f64,
    ) -> Result<(), ObservableError> {
        let pixel = self
            .intensities
            .get_mut((y, x))
            .ok_or(ObservableError::PixelOutOfBounds { x, y })?;
        if intensity != 0.0 && area_cm2 > 0.0 {
            let updated = *pixel + (intensity * area_cm2) / self.pixel_area_cm2;
            if !updated.is_finite() {
                return Err(ObservableError::UnrepresentablePixelIntensity);
            }
            *pixel = updated;
        }
        Ok(())
    }

    /// Returns the specific intensity averaged over each full pixel, indexed by `[y, x]`.
    #[must_use]
    pub fn intensities(&self) -> &RMatrix {
        &self.intensities
    }

    /// Integrates over the map using the pixel solid angle $A_{\rm pixel}/d^2$.
    /// Distance is in $\mathrm{cm}$.
    #[must_use]
    pub fn flux_density(&self, distance_cm: f64) -> f64 {
        let pixels = self
            .intensities
            .iter()
            .map(|&intensity| (intensity, self.pixel_area_cm2));
        integrate_flux_density(pixels, distance_cm)
    }
}

/// Homogeneous-slab observables for one transition.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineObservables {
    /// Excitation temperature $T_{\rm ex}$ in $\mathrm{K}$. Equal populations
    /// per substate give infinity; empty upper and lower levels yield `None`.
    pub excitation_temperature: Option<f64>,
    /// Signed optical depth $\tau_0$ at line center.
    pub optical_depth: f64,
    /// Background-subtracted line-center specific intensity in
    /// $\mathrm{erg\,s^{-1}\,cm^{-2}\,Hz^{-1}\,sr^{-1}}$.
    pub excess_intensity: f64,
    /// Rayleigh-Jeans radiation temperature $T_{\rm R}$ of the excess intensity in $\mathrm{K}$.
    pub radiation_temperature: f64,
    /// Gaussian velocity-integrated intensity $\int T_{\rm R}\,\mathrm{d}v$ in
    /// $\mathrm{K\,km\,s^{-1}}$.
    pub integrated_temperature: f64,
    /// Isotropic-equivalent $4\pi\int\Delta I_\nu\,\mathrm{d}\nu$ in
    /// $\mathrm{erg\,cm^{-2}\,s^{-1}}$.
    pub surface_flux: f64,
}

/// Evaluates homogeneous-slab observables for one line using upper and lower
/// level column densities in $\mathrm{cm^{-2}}$.
///
/// Supply rest frequency in $\mathrm{Hz}$, spontaneous emission rate in
/// $\mathrm{s^{-1}}$, upper-to-lower statistical weight ratio $g_u/g_l$, and
/// incident specific intensity in $\mathrm{erg\,s^{-1}\,cm^{-2}\,Hz^{-1}\,sr^{-1}}$.
/// Multiply the total species column by each level fraction to obtain its column.
///
/// The integrated quantities assume a Gaussian brightness profile with the
/// supplied Doppler width and peak intensity. Strong unsaturated amplification
/// can overflow.
#[must_use]
pub fn slab_line_observables(
    frequency_hz: f64,
    einstein_a: f64,
    weight_ratio: f64,
    upper_column: f64,
    lower_column: f64,
    width: DopplerWidth,
    background_intensity: f64,
) -> LineObservables {
    let line = LineCoefficients::from_populations(
        frequency_hz,
        einstein_a,
        weight_ratio,
        upper_column,
        lower_column,
        width,
    );

    let wavelength = C_CGS / frequency_hz;
    let weighted_lower = weight_ratio * lower_column;
    let difference = weighted_lower - upper_column;
    let photon_temperature = H_CGS * frequency_hz / K_CGS;
    let excitation_temperature = if upper_column == 0.0 && lower_column == 0.0 {
        None
    } else {
        let log_ratio = if difference.abs() <= 0.5 * upper_column && upper_column > 0.0 {
            (difference / upper_column).ln_1p()
        } else {
            weight_ratio.ln() + lower_column.ln() - upper_column.ln()
        };
        Some(photon_temperature / log_ratio)
    };

    let optical_depth = line.absorption;
    // Integrate emissivity directly to keep the zero-opacity limit finite.
    let absorbed = -(-optical_depth).exp_m1();
    let excess_intensity = line.emissivity.mul_add(
        mean_transmission(optical_depth),
        -background_intensity * absorbed,
    );
    let radiation_temperature = excess_intensity * wavelength.powi(2) / (2.0 * K_CGS);
    let velocity_area = PI.sqrt() * width.b();
    let integrated_temperature = radiation_temperature * velocity_area / 1e5;
    let surface_flux = 4.0 * PI * excess_intensity * velocity_area / wavelength;
    LineObservables {
        excitation_temperature,
        optical_depth,
        excess_intensity,
        radiation_temperature,
        integrated_temperature,
        surface_flux,
    }
}

#[cfg(test)]
mod tests {
    use super::ChannelMap;
    use super::ObservableError;

    #[test]
    fn channel_map_accumulates_signed_intensities_and_rejects_nan() {
        let mut map = ChannelMap::new([2, 1], 4.0).unwrap();
        map.add_ray([0, 0], -3.0, 2.0).unwrap();
        map.add_ray([0, 0], 1.0, 2.0).unwrap();
        map.add_ray([1, 0], -2.0, 4.0).unwrap();

        assert!((map.intensities()[[0, 0]] - (-1.0)).abs() < 1e-15);
        assert!((map.intensities()[[0, 1]] - (-2.0)).abs() < 1e-15);

        let distance = 10.0;
        let expected_flux = (-4.0 - 8.0) / (distance * distance);
        assert!((map.flux_density(distance) - expected_flux).abs() < 1e-15);

        assert!(matches!(
            map.add_ray([0, 0], f64::NAN, 1.0),
            Err(ObservableError::UnrepresentablePixelIntensity)
        ));
    }
}
