//! Dust continuum and incident radiation at line wavelengths and frequencies.

use anyhow::Result;
use anyhow::ensure;
use codata::aliases::C_CGS;
use planetes_ext::interp::CubicSpline;
use planetes_ext::interp::linear;
use planetes_ext::physics::Blackbody;

use crate::transfer::transmitted_intensity;

fn check_wavelength(lower: f64, upper: f64, wavelength: f64) -> Result<()> {
    ensure!(
        lower > 0.0 && upper.is_finite() && lower < upper && (lower..=upper).contains(&wavelength),
        "invalid wavelength interval or target"
    );
    Ok(())
}

/// Interpolates an incident stellar spectrum as a power law in wavelength.
/// Supply two ordered $(\lambda,F_\nu)$ samples in consistent units.
/// Returns the supplied value at either endpoint. A zero at either endpoint
/// gives zero throughout the open interval.
///
/// # Errors
///
/// Requires positive finite wavelengths bracketing the target and
/// nonnegative finite spectral values.
pub fn interpolate_stellar_spectrum(endpoints: [(f64, f64); 2], wavelength: f64) -> Result<f64> {
    let [(lower, left), (upper, right)] = endpoints;
    check_wavelength(lower, upper, wavelength)?;
    ensure!(
        [left, right].iter().all(|v| v.is_finite() && *v >= 0.0),
        "invalid stellar spectrum"
    );
    if wavelength <= lower {
        return Ok(left);
    }
    if wavelength >= upper {
        return Ok(right);
    }
    if left == 0.0 || right == 0.0 {
        return Ok(0.0);
    }
    // Relative coordinates resolve narrow wavelength intervals even at large wavelengths.
    let log_ratio = |w: f64| {
        let relative = (w - lower) / lower;
        if relative.is_finite() {
            relative.ln_1p()
        } else {
            w.ln() - lower.ln()
        }
    };
    Ok(linear(
        log_ratio(wavelength),
        &[0.0, log_ratio(upper)],
        &[left.ln(), right.ln()],
    )
    .exp())
}

/// Resamples a boundary spectrum linearly in frequency.
/// Both frequency arrays are in Hz. Values are returned in channel order and
/// retain the input spectral units. Tabulated nodes are preserved exactly,
/// and channels strictly outside the table receive zero.
///
/// # Errors
///
/// Requires a nonempty, strictly increasing grid of positive finite frequencies,
/// one nonnegative finite spectral value per grid point, and positive finite
/// channel frequencies.
pub fn interpolate_boundary_spectrum(
    frequencies_hz: &[f64],
    spectrum: &[f64],
    channel_frequencies_hz: &[f64],
) -> Result<Vec<f64>> {
    ensure!(
        !frequencies_hz.is_empty()
            && frequencies_hz.len() == spectrum.len()
            && frequencies_hz.iter().all(|f| f.is_finite() && *f > 0.0)
            && frequencies_hz.windows(2).all(|pair| pair[0] < pair[1]),
        "invalid boundary spectrum frequency grid"
    );
    ensure!(
        spectrum
            .iter()
            .all(|value| value.is_finite() && *value >= 0.0),
        "invalid boundary spectrum value"
    );
    ensure!(
        channel_frequencies_hz
            .iter()
            .all(|f| f.is_finite() && *f > 0.0),
        "invalid channel frequency"
    );
    Ok(channel_frequencies_hz
        .iter()
        .map(
            |frequency| match frequencies_hz.binary_search_by(|f| f.total_cmp(frequency)) {
                Ok(index) => spectrum[index],
                Err(upper) if upper > 0 && upper < spectrum.len() => {
                    let lower = upper - 1;
                    let span = frequencies_hz[upper] - frequencies_hz[lower];
                    let from_lower = frequency - frequencies_hz[lower];
                    let from_upper = frequencies_hz[upper] - frequency;
                    if from_lower <= from_upper {
                        (from_lower / span)
                            .mul_add(spectrum[upper] - spectrum[lower], spectrum[lower])
                    } else {
                        (from_upper / span)
                            .mul_add(spectrum[lower] - spectrum[upper], spectrum[upper])
                    }
                }
                Err(_) => 0.0,
            },
        )
        .collect())
}

/// A tabulated background interpolated by a natural cubic spline in
/// $\ln\nu$ and $\ln J_\nu$.
pub struct TabulatedBackground {
    frequencies_hz: Vec<f64>,
    intensities: Vec<f64>,
    spline: CubicSpline,
}

impl TabulatedBackground {
    /// Prepares a background from frequencies in Hz and mean specific
    /// intensities in $\mathrm{erg\,s^{-1}\,cm^{-2}\,Hz^{-1}\,sr^{-1}}$.
    /// Apply any dilution before supplying the intensities.
    ///
    /// # Errors
    ///
    /// Requires at least two positive finite, strictly increasing frequencies
    /// with distinct logarithms, and one positive finite intensity per frequency.
    pub fn new(frequencies_hz: &[f64], intensities: &[f64]) -> Result<Self> {
        ensure!(
            frequencies_hz
                .iter()
                .chain(intensities)
                .all(|&x| x.is_finite() && x > 0.0),
            "expected positive finite background frequencies and intensities"
        );
        let log_frequencies: Vec<_> = frequencies_hz.iter().map(|f| f.ln()).collect();
        let log_intensities: Vec<_> = intensities.iter().map(|j| j.ln()).collect();
        let spline = CubicSpline::new(&log_frequencies, &log_intensities)?;
        Ok(Self {
            frequencies_hz: frequencies_hz.to_vec(),
            intensities: intensities.to_vec(),
            spline,
        })
    }

    /// Evaluates the tabulated contribution at a frequency in Hz. Preserves
    /// the supplied values at the nodes and returns zero outside the table.
    ///
    /// # Errors
    ///
    /// Requires a positive finite frequency and a representable result.
    pub fn mean_intensity(&self, frequency_hz: f64) -> Result<f64> {
        ensure!(
            frequency_hz.is_finite() && frequency_hz > 0.0,
            "invalid background frequency"
        );
        match self
            .frequencies_hz
            .binary_search_by(|f| f.total_cmp(&frequency_hz))
        {
            Ok(index) => Ok(self.intensities[index]),
            Err(upper) if upper > 0 && upper < self.frequencies_hz.len() => {
                let intensity = self.spline.eval(frequency_hz.ln()).exp();
                ensure!(
                    intensity.is_finite(),
                    "unrepresentable background intensity"
                );
                Ok(intensity)
            }
            Err(_) => Ok(0.0),
        }
    }
}

/// Mean specific intensity of the composite Galactic background near the Sun.
/// Supply frequency in Hz. The result is in
/// $\mathrm{erg\,s^{-1}\,cm^{-2}\,Hz^{-1}\,sr^{-1}}$.
/// The piecewise fit includes the microwave background at low frequencies
/// and returns zero above $109678.76\,\mathrm{cm^{-1}}$ in wavenumber.
/// See [van der Tak et al. (2007), Section 3.2](https://scixplorer.org/abs/2007A%26A...468..627V).
///
/// # Errors
///
/// Requires a positive finite frequency and a representable intensity.
pub fn galactic_background(frequency_hz: f64) -> Result<f64> {
    ensure!(
        frequency_hz.is_finite() && frequency_hz > 0.0,
        "invalid background frequency"
    );
    let wavenumber = frequency_hz / C_CGS;
    let wavelength_angstrom = || 1e8 / wavenumber;
    // The microwave intensity rounds to zero at subnormal frequencies.
    let microwave = || Blackbody::new(2.725).b_nu(frequency_hz.max(f64::MIN_POSITIVE));

    let intensity = if frequency_hz <= 10.0 * C_CGS {
        let synchrotron = 0.3 * 1.767e-19 * C_CGS.powf(0.75) * frequency_hz.powf(-0.75);
        microwave() + synchrotron
    } else if frequency_hz <= 104.98 * C_CGS {
        let dust = Blackbody::new(23.3).b_nu(frequency_hz);
        microwave() + 0.3 * 5.846e-7 * wavenumber.powf(1.65) * dust
    } else if frequency_hz <= 1113.126 * C_CGS {
        1.3853e-12 * wavenumber.powf(-1.8381)
    } else if frequency_hz <= 4461.40 * C_CGS {
        1e-18
            * (18.213_601 - 0.023_017_717 * wavenumber + 1.102_970_5e-5 * wavenumber.powi(2)
                - 2.188_738_3e-9 * wavenumber.powi(3)
                + 1.572_853_3e-13 * wavenumber.powi(4))
    } else if frequency_hz <= 8333.33 * C_CGS {
        1e-18
            * (-2.430_472_6 + 0.002_026_115_2 * wavenumber - 2.083_071_5e-7 * wavenumber.powi(2)
                + 6.170_339_3e-12 * wavenumber.powi(3))
    } else if frequency_hz <= 14286.0 * C_CGS {
        10.0_f64.powf(-17.092_474 - 4.215_365_6e-5 * wavenumber)
    } else if frequency_hz <= 40000.0 * C_CGS {
        let wavelength = wavelength_angstrom();
        1.581e-24
            * wavenumber
            * (-1.750_687_7e-14 * wavelength.powi(4)
                + 3.903_018_9e-10 * wavelength.powi(3)
                + 3.128_217_4e-7 * wavelength.powi(2)
                - 3.018_902_4e-3 * wavelength
                + 2.084_515_5)
    } else if frequency_hz <= 55556.0 * C_CGS {
        1.581e-24 * wavenumber * (-0.560_200_85 + 9.806_303e-4 * wavelength_angstrom())
    } else if frequency_hz <= 90909.0 * C_CGS {
        let wavelength = wavelength_angstrom();
        1.581e-25
            * wavenumber
            * (-21.822_255 + 3.207_280_0e-2 * wavelength - 7.340_851_8e-6 * wavelength.powi(2))
    } else if frequency_hz <= 109_678.76 * C_CGS {
        let wavelength = wavelength_angstrom();
        1.581e-25
            * wavenumber
            * (30.955_076 - 7.339_350_9e-2 * wavelength + 4.490_643_3e-5 * wavelength.powi(2))
    } else {
        0.0
    };
    ensure!(
        intensity.is_finite() && intensity >= 0.0,
        "unrepresentable background intensity"
    );
    Ok(intensity)
}

/// Local dust extinction and total continuum source function.
#[derive(Clone, Copy, Debug)]
pub struct ContinuumSample {
    /// Extinction coefficient $\alpha_\nu$ in $\mathrm{cm^{-1}}$.
    pub extinction: f64,
    /// Source function $S_\nu$ in $\mathrm{erg\,s^{-1}\,cm^{-2}\,Hz^{-1}\,sr^{-1}}$.
    pub source_function: f64,
}

impl ContinuumSample {
    pub(crate) fn validate(self) -> Result<()> {
        ensure!(
            self.extinction.is_finite()
                && self.extinction >= 0.0
                && self.source_function.is_finite()
                && self.source_function >= 0.0,
            "invalid dust continuum sample"
        );
        Ok(())
    }

    /// Linearly interpolates $\alpha_\nu$ and $S_\nu$ in wavelength.
    /// Supply both endpoint samples in increasing wavelength order and use
    /// the same wavelength unit throughout. The local continuum emissivity
    /// is the product $j_\nu=\alpha_\nu S_\nu$ of the interpolated values.
    ///
    /// # Errors
    ///
    /// Requires positive finite wavelengths bracketing the target and
    /// nonnegative finite extinction and source function at both endpoints.
    pub fn interpolate(endpoints: [(f64, Self); 2], wavelength: f64) -> Result<Self> {
        let [(lower, left), (upper, right)] = endpoints;
        check_wavelength(lower, upper, wavelength)?;
        left.validate()?;
        right.validate()?;
        let span = upper - lower;
        let w_left = (upper - wavelength) / span;
        let w_right = (wavelength - lower) / span;
        Ok(Self {
            extinction: left.extinction.mul_add(w_left, right.extinction * w_right),
            source_function: left
                .source_function
                .mul_add(w_left, right.source_function * w_right),
        })
    }
}

/// Precomputed dust transmission and emission for a uniform segment at one wavelength.
#[derive(Clone, Copy, Debug)]
pub struct ContinuumSegment {
    optical_depth: f64,
    transmission: f64,
    emitted: f64,
}

impl ContinuumSegment {
    /// Precomputes the formal solution using path length in $\mathrm{cm}$.
    ///
    /// # Errors
    ///
    /// Requires a valid continuum sample and a nonnegative finite length.
    pub fn new(sample: ContinuumSample, length_cm: f64) -> Result<Self> {
        sample.validate()?;
        ensure!(
            length_cm.is_finite() && length_cm >= 0.0,
            "invalid continuum segment length"
        );
        let optical_depth = sample.extinction * length_cm;
        let emitted =
            if sample.source_function == 0.0 || sample.extinction == 0.0 || length_cm == 0.0 {
                0.0
            } else if optical_depth < f64::MIN_POSITIVE {
                // In this thin limit, the emissivity times length can survive optical-depth underflow.
                (sample.source_function.ln() + sample.extinction.ln() + length_cm.ln()).exp()
            } else {
                sample.source_function * -(-optical_depth).exp_m1()
            };
        Ok(Self {
            optical_depth,
            transmission: (-optical_depth).exp(),
            emitted,
        })
    }

    /// Applies $I_{\mathrm{out}}=I_{\mathrm{in}}\exp(-\tau)+I_{\mathrm{emit}}$.
    /// The incident and returned specific intensities use the source function's units.
    ///
    /// # Errors
    ///
    /// Requires a nonnegative finite incident intensity and a finite result.
    pub fn advance(self, incident: f64) -> Result<f64> {
        ensure!(
            incident.is_finite() && incident >= 0.0,
            "invalid incident continuum intensity"
        );
        let outgoing = if self.transmission.is_normal() {
            incident.mul_add(self.transmission, self.emitted)
        } else {
            transmitted_intensity(incident, self.optical_depth) + self.emitted
        };
        ensure!(outgoing.is_finite(), "unrepresentable continuum intensity");
        Ok(outgoing)
    }
}
