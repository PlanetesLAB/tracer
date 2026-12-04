//! Homogeneous line observables, observer channel wavelengths, and unresolved flux density.

use std::f64::consts::PI;

use anyhow::ensure;
use anyhow::{Context, Result};
use codata::aliases::{C_CGS, H_CGS, K_CGS};
use planetes_ext::types::RMatrix;

use crate::line::DopplerWidth;
use crate::line::{absorption_cross_section, emission_per_particle};
use crate::transfer::mean_transmission;

/// Returns ascending frequency samples and their common integration weight, in Hz.
/// The samples span $\nu_0 \pm \nu_0 V/c$ using the first-order Doppler relation,
/// where $V$ is the velocity half-width in $\mathrm{cm\,s^{-1}}$.
/// Both endpoints are included and receive the same weight as interior samples.
///
/// # Errors
///
/// Requires a positive finite rest frequency, $0<V<c$, at least two points,
/// and distinct, positive, representable frequencies and weight.
pub fn frequency_passband(
    rest_frequency_hz: f64,
    velocity_half_width_cm_s: f64,
    points: u32,
) -> Result<(Vec<f64>, f64)> {
    ensure!(
        rest_frequency_hz.is_finite() && rest_frequency_hz > 0.0,
        "invalid rest frequency"
    );
    ensure!(
        velocity_half_width_cm_s > 0.0 && velocity_half_width_cm_s < C_CGS && points >= 2,
        "invalid passband half-width or sample count"
    );
    let half_intervals = 0.5 * f64::from(points - 1);
    let half_span = rest_frequency_hz * (velocity_half_width_cm_s / C_CGS);
    let weight = half_span / half_intervals;
    ensure!(
        weight.is_finite() && weight > 0.0,
        "unrepresentable passband weight"
    );
    let mut frequencies = Vec::new();
    frequencies.try_reserve_exact(usize::try_from(points)?)?;
    for i in 0..points {
        let frequency = (f64::from(i) - half_intervals).mul_add(weight, rest_frequency_hz);
        ensure!(
            frequency.is_finite() && frequency > *frequencies.last().unwrap_or(&0.0),
            "unrepresentable passband frequency grid"
        );
        frequencies.push(frequency);
    }
    Ok((frequencies, weight))
}

/// Maps a unit uniform draw $u\in[0,1)$ to $v_{\rm centre}+(u-1/2)\Delta v$.
/// The centre, full channel width $\Delta v$, and result are in
/// $\mathrm{cm\,s^{-1}}$. Use the same sampled velocity along the entire ray.
///
/// # Errors
///
/// Requires a finite centre, positive finite width, a draw in $[0,1)$,
/// and a finite sampled velocity.
pub fn sample_channel_velocity(centre_cm_s: f64, width_cm_s: f64, unit_sample: f64) -> Result<f64> {
    ensure!(
        centre_cm_s.is_finite() && width_cm_s.is_finite() && width_cm_s > 0.0,
        "invalid channel centre or width"
    );
    ensure!((0.0..1.0).contains(&unit_sample), "invalid unit sample");
    let velocity = (unit_sample - 0.5).mul_add(width_cm_s, centre_cm_s);
    ensure!(velocity.is_finite(), "unrepresentable sampled velocity");
    Ok(velocity)
}

/// Returns the channel wavelength $\lambda=\lambda_0\sqrt{(c-v)/(c+v)}$
/// in the same unit as the rest wavelength. Supply the channel velocity
/// in $\mathrm{cm\,s^{-1}}$, positive toward the observer.
///
/// # Errors
///
/// Requires a positive finite rest wavelength, $|v|<c$, and a representable
/// positive channel wavelength.
pub fn channel_wavelength(rest_wavelength: f64, channel_velocity: f64) -> Result<f64> {
    ensure!(
        rest_wavelength.is_finite() && rest_wavelength > 0.0,
        "invalid rest wavelength"
    );
    ensure!(channel_velocity.abs() < C_CGS, "invalid channel velocity");
    let wavelength =
        rest_wavelength * ((C_CGS - channel_velocity) / (C_CGS + channel_velocity)).sqrt();
    ensure!(
        wavelength.is_finite() && wavelength > 0.0,
        "unrepresentable channel wavelength"
    );
    Ok(wavelength)
}

/// Integrates one observer channel, $F_\nu=\sum_i I_{\nu,i}A_i/d^2$.
/// Each ray supplies its emergent specific intensity in
/// $\mathrm{erg\,s^{-1}\,cm^{-2}\,Hz^{-1}\,sr^{-1}}$ and effective projected
/// area in $\mathrm{cm^2}$, in that order. For $N$ equally weighted disk
/// samplings, supply $A_i/N$. Include a separately traced direct stellar
/// contribution once, with its full projected area.
///
/// Supply distance in $\mathrm{cm}$. The result is in
/// $\mathrm{erg\,s^{-1}\,cm^{-2}\,Hz^{-1}}$.
///
/// # Errors
///
/// Requires positive finite distance, nonnegative finite intensities and areas,
/// and representable flux density.
pub fn flux_density(rays: &[(f64, f64)], distance_cm: f64) -> Result<f64> {
    integrate_flux_density(rays.iter().copied(), distance_cm)
}

fn integrate_flux_density(
    samples: impl Iterator<Item = (f64, f64)>,
    distance_cm: f64,
) -> Result<f64> {
    ensure!(
        distance_cm.is_finite() && distance_cm > 0.0,
        "invalid observer distance"
    );
    let mut flux = 0.0;
    for (intensity, area) in samples {
        ensure!(
            intensity.is_finite() && intensity >= 0.0 && area.is_finite() && area >= 0.0,
            "invalid ray intensity or projected area"
        );
        if intensity > 0.0 && area > 0.0 {
            let scaled_intensity = intensity / distance_cm;
            let scaled_area = area / distance_cm;
            flux = if scaled_intensity.is_normal() && scaled_area.is_normal() {
                scaled_intensity.mul_add(scaled_area, flux)
            } else {
                flux + (intensity.ln() + area.ln() - 2.0 * distance_cm.ln()).exp()
            };
        }
    }
    ensure!(flux.is_finite(), "unrepresentable flux density");
    Ok(flux)
}

/// One observer channel on a rectangular grid of equal projected pixel areas.
pub struct ChannelImage {
    intensities: RMatrix,
    pixel_area_cm2: f64,
}

impl ChannelImage {
    /// Creates a zero-intensity image with shape `[width, height]` and a pixel
    /// area in $\mathrm{cm^2}$.
    ///
    /// # Errors
    ///
    /// Requires nonzero dimensions, a positive finite pixel area, and sufficient storage.
    pub fn new([width, height]: [usize; 2], pixel_area_cm2: f64) -> Result<Self> {
        ensure!(
            width > 0 && height > 0 && pixel_area_cm2.is_finite() && pixel_area_cm2 > 0.0,
            "invalid image dimensions or pixel area"
        );
        let size = width
            .checked_mul(height)
            .context("image dimensions overflow")?;
        let mut pixels = Vec::new();
        pixels.try_reserve_exact(size)?;
        pixels.resize(size, 0.0);
        Ok(Self {
            intensities: RMatrix::from_shape_vec((height, width), pixels)?,
            pixel_area_cm2,
        })
    }

    /// Adds a ray to the zero-based pixel `[x, y]`. Supply specific intensity
    /// and the effective projected area inside that pixel in $\mathrm{cm^2}$.
    /// The contribution to the pixel mean is $I_\nu A_{\rm ray}/A_{\rm pixel}$.
    ///
    /// # Errors
    ///
    /// Requires an in-bounds pixel, finite nonnegative inputs, and a
    /// representable resulting pixel intensity.
    pub fn add_ray(&mut self, [x, y]: [usize; 2], intensity: f64, area_cm2: f64) -> Result<()> {
        ensure!(
            intensity.is_finite() && intensity >= 0.0 && area_cm2.is_finite() && area_cm2 >= 0.0,
            "invalid ray intensity or projected area"
        );
        let pixel = self
            .intensities
            .get_mut((y, x))
            .context("pixel outside image")?;
        if intensity > 0.0 && area_cm2 > 0.0 {
            let weight = area_cm2 / self.pixel_area_cm2;
            let updated = if weight.is_normal() {
                intensity.mul_add(weight, *pixel)
            } else {
                *pixel + (intensity.ln() + area_cm2.ln() - self.pixel_area_cm2.ln()).exp()
            };
            ensure!(updated.is_finite(), "unrepresentable pixel intensity");
            *pixel = updated;
        }
        Ok(())
    }

    /// Returns the intensity averaged over each full pixel, indexed by `[y, x]`.
    #[must_use]
    pub fn intensities(&self) -> &RMatrix {
        &self.intensities
    }

    /// Integrates over the image using the pixel solid angle $A_{\rm pixel}/d^2$.
    /// The distance is in $\mathrm{cm}$.
    ///
    /// # Errors
    ///
    /// Requires a positive finite distance and a representable flux density.
    pub fn flux_density(&self, distance_cm: f64) -> Result<f64> {
        let pixels = self
            .intensities
            .iter()
            .map(|&intensity| (intensity, self.pixel_area_cm2));
        integrate_flux_density(pixels, distance_cm)
    }
}

/// Replaces the constant continuum used to trace a window with a sloping baseline.
/// Supply flux densities in a common unit and channels uniformly spaced in
/// velocity. The two replacement values are the continuum at the first and
/// last channels, with linear interpolation in between.
///
/// Each output pair contains the corrected total and the replacement continuum.
/// Their difference is the signed excess relative to the traced continuum.
/// The additive correction can yield a negative total for deep absorption.
/// An empty window gives an empty result.
///
/// # Errors
///
/// Requires finite, nonnegative inputs and representable corrected fluxes.
/// For a single channel, the edge values must agree.
pub fn replace_continuum(
    traced_flux: &[f64],
    traced_continuum: f64,
    edge_continuum: [f64; 2],
) -> Result<Vec<(f64, f64)>> {
    let [first, last] = edge_continuum;
    ensure!(
        [first, last, traced_continuum]
            .iter()
            .all(|flux| flux.is_finite() && *flux >= 0.0),
        "invalid continuum flux density"
    );
    #[allow(clippy::float_cmp)]
    let consistent_edges = traced_flux.len() != 1 || first == last;
    ensure!(
        consistent_edges,
        "continuum edges differ for a single channel"
    );
    let intervals = traced_flux.len().saturating_sub(1);
    let mut corrected = Vec::new();
    corrected.try_reserve_exact(traced_flux.len())?;
    for (i, &total) in traced_flux.iter().enumerate() {
        ensure!(
            total.is_finite() && total >= 0.0,
            "invalid traced flux density"
        );
        let from_last = intervals - i;
        #[allow(clippy::cast_precision_loss)]
        let weight = i.min(from_last) as f64 / intervals.max(1) as f64;
        let continuum = if i <= from_last {
            weight.mul_add(last - first, first)
        } else {
            weight.mul_add(first - last, last)
        };
        // Subtract the traced continuum from the nearer term to limit cancellation.
        let excess = total - traced_continuum;
        let continuum_change = continuum - traced_continuum;
        let flux = if continuum_change.abs() < excess.abs() {
            total + continuum_change
        } else {
            continuum + excess
        };
        ensure!(flux.is_finite(), "unrepresentable corrected flux density");
        corrected.push((flux, continuum));
    }
    Ok(corrected)
}

/// A spectral window sampled in bins of increasing observer frequency.
pub struct SpectralWindow<'a> {
    /// Bin edges in Hz, with one more edge than flux-density pair.
    pub frequency_edges_hz: &'a [f64],
    /// Total and continuum flux densities, in a common unit.
    pub flux_density: &'a [(f64, f64)],
}

/// Flux densities over one retained frequency interval.
pub struct SpectralBin {
    /// Lower and upper frequency edges in Hz.
    pub frequency_edges_hz: [f64; 2],
    /// Total flux density, which may be signed after continuum correction.
    pub total: f64,
    /// Continuum flux density in the same unit as the total.
    pub continuum: f64,
}

impl SpectralWindow<'_> {
    /// Stitches windows into disjoint bins in increasing observer frequency.
    ///
    /// The window starting at shorter wavelength owns the overlap. For equal
    /// starting wavelengths, the earlier input window takes precedence.
    /// Flux densities are held constant across each bin, so a partially
    /// covered bin retains its original values over its uncovered interval.
    /// Gaps between windows are preserved.
    ///
    /// # Errors
    ///
    /// Requires positive finite, strictly increasing frequency edges, one
    /// (total, continuum) pair per bin, and finite flux densities with a
    /// nonnegative continuum.
    pub fn stitch(windows: &[Self]) -> Result<Vec<SpectralBin>> {
        let mut ordered = Vec::new();
        for window in windows {
            let edges = window.frequency_edges_hz;
            ensure!(
                edges.len().checked_sub(1) == Some(window.flux_density.len())
                    && edges.iter().all(|&edge| edge.is_finite() && edge > 0.0)
                    && edges.windows(2).all(|pair| pair[0] < pair[1]),
                "invalid spectral window frequency edges"
            );
            ensure!(
                window.flux_density.iter().all(|&(total, continuum)| {
                    total.is_finite() && continuum.is_finite() && continuum >= 0.0
                }),
                "invalid spectral window flux density"
            );
            if !window.flux_density.is_empty() {
                ordered.push((edges[edges.len() - 1], window));
            }
        }
        ordered.sort_by(|(left, _), (right, _)| right.total_cmp(left));

        let mut upper_limit = f64::INFINITY;
        let mut bins = Vec::new();
        for (_, window) in ordered {
            let edges = window.frequency_edges_hz;
            for (pair, &(total, continuum)) in edges.windows(2).zip(window.flux_density).rev() {
                let lower = pair[0];
                let upper = pair[1].min(upper_limit);
                if lower < upper {
                    bins.push(SpectralBin {
                        frequency_edges_hz: [lower, upper],
                        total,
                        continuum,
                    });
                }
            }
            upper_limit = upper_limit.min(edges[0]);
        }
        bins.reverse();
        Ok(bins)
    }
}

/// Integrates the continuum-subtracted flux density over frequency.
/// Supply each channel as $(F_\nu,F_{\nu,\mathrm{cont}},\Delta\nu)$, with
/// both flux densities in $\mathrm{erg\,s^{-1}\,cm^{-2}\,Hz^{-1}}$ and the width in Hz.
/// The result is in $\mathrm{erg\,s^{-1}\,cm^{-2}}$ and is negative for net absorption.
/// An empty spectrum gives zero.
///
/// # Errors
///
/// Requires nonnegative finite flux densities, positive finite widths, and
/// representable channel contributions and sums.
pub fn integrated_line_flux(channels: &[(f64, f64, f64)]) -> Result<f64> {
    let mut sum = CompensatedSum::default();
    for &(total, continuum, width_hz) in channels {
        sum.add(line_flux_contribution(total, continuum, width_hz)?);
    }
    sum.finish("unrepresentable integrated line flux")
}

/// Returns the signed wavelength centroid of a continuum-subtracted line.
/// Supply each channel as $(\lambda,F_\nu,F_{\nu,\mathrm{cont}},\Delta\nu)$,
/// with the same flux density and width units as in [integrated_line_flux].
/// The centroid uses weights $(F_\nu-F_{\nu,\mathrm{cont}})\Delta\nu$ and
/// shares the input wavelength unit. Mixed emission and absorption can place
/// it outside the sampled interval. Returns None when the net flux is zero.
///
/// # Errors
///
/// Requires positive finite wavelengths, valid flux densities and widths,
/// and representable channel contributions, moments and centroid.
pub fn line_centroid(channels: &[(f64, f64, f64, f64)]) -> Result<Option<f64>> {
    let Some(&(origin, ..)) = channels.first() else {
        return Ok(None);
    };
    let mut flux = CompensatedSum::default();
    let mut moment = CompensatedSum::default();
    for &(wavelength, total, continuum, width_hz) in channels {
        ensure!(
            wavelength.is_finite() && wavelength > 0.0,
            "invalid channel wavelength"
        );
        let contribution = line_flux_contribution(total, continuum, width_hz)?;
        flux.add(contribution);
        moment.add((wavelength - origin) * contribution);
    }
    let flux = flux.finish("unrepresentable integrated line flux")?;
    if flux == 0.0 {
        return Ok(None);
    }
    let centroid = origin + moment.finish("unrepresentable line moment")? / flux;
    ensure!(centroid.is_finite(), "unrepresentable line centroid");
    Ok(Some(centroid))
}

fn line_flux_contribution(total: f64, continuum: f64, width_hz: f64) -> Result<f64> {
    ensure!(
        total.is_finite() && total >= 0.0 && continuum.is_finite() && continuum >= 0.0,
        "invalid channel flux density"
    );
    ensure!(
        width_hz.is_finite() && width_hz > 0.0,
        "invalid channel frequency width"
    );
    Ok((total - continuum) * width_hz)
}

#[derive(Default)]
struct CompensatedSum {
    sum: f64,
    correction: f64,
}

impl CompensatedSum {
    fn add(&mut self, contribution: f64) {
        let next = self.sum + contribution;
        // Preserve weak channels when stronger emission and absorption cancel.
        self.correction += if self.sum.abs() >= contribution.abs() {
            (self.sum - next) + contribution
        } else {
            (contribution - next) + self.sum
        };
        self.sum = next;
    }

    fn finish(self, error: &str) -> Result<f64> {
        let result = self.sum + self.correction;
        ensure!(result.is_finite(), "{error}");
        Ok(result)
    }
}

/// Homogeneous-source observables for one transition.
pub struct LineObservables {
    /// Excitation temperature in K. Equal populations per substate give infinity.
    /// Empty upper and lower levels have no defined excitation temperature.
    pub excitation_temperature: Option<f64>,
    /// Signed optical depth at line centre.
    pub optical_depth: f64,
    /// Background-subtracted line-centre specific intensity in
    /// $\mathrm{erg\,s^{-1}\,cm^{-2}\,Hz^{-1}\,sr^{-1}}$.
    pub excess_intensity: f64,
    /// Rayleigh-Jeans temperature of the excess intensity in K.
    pub radiation_temperature: f64,
    /// Gaussian velocity integral in $\mathrm{K\,km\,s^{-1}}$.
    pub integrated_temperature: f64,
    /// Isotropic-equivalent $4\pi\int\Delta I_\nu\,d\nu$, in $\mathrm{erg\,cm^{-2}\,s^{-1}}$.
    pub surface_flux: f64,
}

/// Evaluates one line using upper and lower level columns in $\mathrm{cm^{-2}}$.
/// Supply the rest frequency in Hz, spontaneous rate in $\mathrm{s^{-1}}$,
/// upper-to-lower statistical weight ratio, and incident specific intensity in
/// $\mathrm{erg\,s^{-1}\,cm^{-2}\,Hz^{-1}\,sr^{-1}}$.
/// Multiply the molecular column by each level fraction to obtain its column.
///
/// The integrals assume a Gaussian brightness profile with the supplied Doppler
/// width and the calculated peak. Opacity broadening can change the actual profile.
///
/// # Errors
///
/// Requires positive finite frequency and weight ratio, nonnegative finite
/// columns, spontaneous rate and background intensity, and representable
/// transfer results. Strong unsaturated amplification can overflow.
pub fn homogeneous_line(
    frequency_hz: f64,
    einstein_a: f64,
    weight_ratio: f64,
    upper_column: f64,
    lower_column: f64,
    width: DopplerWidth,
    background_intensity: f64,
) -> Result<LineObservables> {
    ensure!(
        frequency_hz.is_finite() && frequency_hz > 0.0,
        "invalid line frequency"
    );
    ensure!(
        weight_ratio.is_finite() && weight_ratio > 0.0,
        "invalid statistical weight ratio"
    );
    ensure!(
        [upper_column, lower_column, einstein_a, background_intensity]
            .iter()
            .all(|x| x.is_finite() && *x >= 0.0),
        "invalid column, spontaneous rate, or background intensity"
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

    let cross_section = absorption_cross_section(wavelength, einstein_a, width);
    let optical_depth = cross_section * difference;
    let emission = emission_per_particle(einstein_a, width) * upper_column;
    // Integrate emissivity directly to keep the zero-opacity limit finite.
    let absorbed = -(-optical_depth).exp_m1();
    let excess_intensity = emission.mul_add(
        mean_transmission(optical_depth),
        -background_intensity * absorbed,
    );
    let radiation_temperature = excess_intensity * wavelength.powi(2) / (2.0 * K_CGS);
    let velocity_area = PI.sqrt() * width.b();
    let integrated_temperature = radiation_temperature * velocity_area / 1e5;
    let surface_flux = 4.0 * PI * excess_intensity * velocity_area / wavelength;
    ensure!(
        [
            optical_depth,
            excess_intensity,
            radiation_temperature,
            integrated_temperature,
            surface_flux
        ]
        .iter()
        .all(|x| x.is_finite()),
        "unrepresentable homogeneous line observable"
    );
    Ok(LineObservables {
        excitation_temperature,
        optical_depth,
        excess_intensity,
        radiation_temperature,
        integrated_temperature,
        surface_flux,
    })
}
