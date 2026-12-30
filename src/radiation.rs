//! Interstellar radiation fields and dust continuum transfer.

use std::fmt;

use codata::aliases::C_CGS;
use planetes_ext::interp::CubicSpline;
use planetes_ext::interp::SplineError;
use planetes_ext::physics::Blackbody;
use thiserror::Error;

use crate::transfer::transmitted_intensity;

/// Errors returned when preparing radiation fields.
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum RadiationError {
    #[error("expected positive finite radiation frequencies and intensities")]
    InvalidSample,

    #[error(transparent)]
    Spline(#[from] SplineError),
}

/// A tabulated radiation field interpolated by a natural cubic spline in
/// $\ln\nu$ and $\ln J_\nu$.
pub struct TabulatedRadiationField {
    frequencies_hz: Vec<f64>,
    intensities: Vec<f64>,
    spline: CubicSpline,
}

impl fmt::Debug for TabulatedRadiationField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TabulatedRadiationField")
            .field("frequencies_hz", &self.frequencies_hz)
            .field("intensities", &self.intensities)
            .finish_non_exhaustive()
    }
}

impl TabulatedRadiationField {
    /// Prepares a radiation field from frequencies in $\mathrm{Hz}$ and mean
    /// specific intensities in $\mathrm{erg\,s^{-1}\,cm^{-2}\,Hz^{-1}\,sr^{-1}}$.
    /// Apply any dilution before supplying the intensities.
    ///
    /// # Errors
    /// Returns [`RadiationError`] if any sample is nonpositive or non-finite, or
    /// if the spline cannot be constructed (fewer than two strictly ascending
    /// frequency nodes or mismatched lengths).
    pub fn new(frequencies_hz: &[f64], intensities: &[f64]) -> Result<Self, RadiationError> {
        if !frequencies_hz
            .iter()
            .chain(intensities)
            .all(|&x| x.is_finite() && x > 0.0)
        {
            return Err(RadiationError::InvalidSample);
        }
        let log_frequencies: Vec<_> = frequencies_hz.iter().map(|f| f.ln()).collect();
        let log_intensities: Vec<_> = intensities.iter().map(|j| j.ln()).collect();
        let spline = CubicSpline::new(&log_frequencies, &log_intensities)?;
        Ok(Self {
            frequencies_hz: frequencies_hz.to_vec(),
            intensities: intensities.to_vec(),
            spline,
        })
    }

    /// Evaluates the tabulated mean specific intensity at `frequency_hz` ($\mathrm{Hz}$).
    /// Preserves supplied values at the nodes and returns zero outside the table.
    #[must_use]
    pub fn mean_intensity(&self, frequency_hz: f64) -> f64 {
        match self
            .frequencies_hz
            .binary_search_by(|f| f.total_cmp(&frequency_hz))
        {
            Ok(index) => self.intensities[index],
            Err(upper) if upper > 0 && upper < self.frequencies_hz.len() => {
                self.spline.eval(frequency_hz.ln()).exp()
            }
            Err(_) => 0.0,
        }
    }
}

/// Mean specific intensity of the composite Galactic interstellar radiation
/// field (ISRF) near the Sun.
///
/// Supply frequency in $\mathrm{Hz}$. The result is in
/// $\mathrm{erg\,s^{-1}\,cm^{-2}\,Hz^{-1}\,sr^{-1}}$. The piecewise fit
/// includes the cosmic microwave background at low frequencies and returns zero
/// above $109678.76\,\mathrm{cm^{-1}}$ in wavenumber.
/// See [van der Tak et al. (2007), Section 3.2](https://scixplorer.org/abs/2007A%26A...468..627V).
#[must_use]
pub fn galactic_isrf(frequency_hz: f64) -> f64 {
    let wavenumber = frequency_hz / C_CGS;
    let wavelength_angstrom = || 1e8 / wavenumber;
    // The microwave intensity rounds to zero at subnormal frequencies.
    let microwave = || Blackbody::new(2.725).b_nu(frequency_hz.max(f64::MIN_POSITIVE));

    if frequency_hz <= 10.0 * C_CGS {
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
    }
}

/// Local dust extinction coefficient and total continuum source function.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ContinuumCoefficients {
    /// Extinction coefficient $\alpha_\nu$ in $\mathrm{cm^{-1}}$.
    pub extinction: f64,
    /// Source function $S_\nu$ in $\mathrm{erg\,s^{-1}\,cm^{-2}\,Hz^{-1}\,sr^{-1}}$.
    pub source_function: f64,
}

impl ContinuumCoefficients {
    /// Linearly interpolates $\alpha_\nu$ and $S_\nu$ in wavelength.
    ///
    /// Supply both endpoint samples in increasing wavelength order using a
    /// consistent wavelength unit. The local continuum emissivity is the
    /// product $j_\nu=\alpha_\nu S_\nu$ of the interpolated values.
    #[must_use]
    pub fn interpolate(endpoints: [(f64, Self); 2], wavelength: f64) -> Self {
        let [(lower, left), (upper, right)] = endpoints;
        let span = upper - lower;
        let w_left = (upper - wavelength) / span;
        let w_right = (wavelength - lower) / span;
        Self {
            extinction: left.extinction.mul_add(w_left, right.extinction * w_right),
            source_function: left
                .source_function
                .mul_add(w_left, right.source_function * w_right),
        }
    }
}

/// Continuum emissivity and extinction in one cell at one frequency.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ContinuumEmissivity {
    /// Continuum emissivity $j_{\nu}$ in $\mathrm{erg\,s^{-1}\,cm^{-3}\,Hz^{-1}\,sr^{-1}}$.
    pub emissivity: f64,
    /// Continuum extinction $\alpha_{\nu}$ in $\mathrm{cm^{-1}}$.
    pub extinction: f64,
}

impl ContinuumEmissivity {
    /// Precomputes the piecewise-constant formal solution across a uniform segment of
    /// length `length_cm` ($\mathrm{cm}$) via [`ContinuumSegment::from_emissivity`].
    #[must_use]
    #[inline]
    pub fn segment(self, length_cm: f64) -> ContinuumSegment {
        ContinuumSegment::from_emissivity(self.emissivity, self.extinction, length_cm)
    }
}

/// Precomputed dust transmission and emission for a uniform segment at one wavelength.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContinuumSegment {
    optical_depth: f64,
    transmission: f64,
    emitted: f64,
}

impl ContinuumSegment {
    /// Precomputes the formal solution using path length in $\mathrm{cm}$.
    #[must_use]
    pub fn new(sample: ContinuumCoefficients, length_cm: f64) -> Self {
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
        Self {
            optical_depth,
            transmission: (-optical_depth).exp(),
            emitted,
        }
    }

    /// Precomputes the piecewise-constant formal solution from emissivity
    /// $j_{\nu}$ ($\mathrm{erg\,s^{-1}\,cm^{-3}\,Hz^{-1}\,sr^{-1}}$), extinction
    /// $\alpha_{\nu} \ge 0$ ($\mathrm{cm}^{-1}$), and path length `length_cm` ($\mathrm{cm}$)
    /// using at most one transcendental evaluation.
    ///
    /// Unlike [`Self::new`], this works directly with emissivity and therefore handles
    /// optically thin or zero-extinction segments without dividing by $\alpha_{\nu}$.
    #[must_use]
    #[inline]
    pub fn from_emissivity(emissivity: f64, extinction: f64, length_cm: f64) -> Self {
        let tau = extinction * length_cm;
        let (transmission, emitted) = if tau <= 0.0 {
            (1.0, emissivity * length_cm)
        } else if tau <= 1e-4 {
            let mean_t = 1.0 - tau * (0.5 - tau * (1.0 / 6.0 - tau * (1.0 / 24.0)));
            (1.0 - tau * mean_t, emissivity * length_cm * mean_t)
        } else if tau > 700.0 {
            let emitted = if emissivity == 0.0 {
                0.0
            } else {
                emissivity / extinction
            };
            (0.0, emitted)
        } else if tau > 1.0 {
            let exp_neg = (-tau).exp();
            let emitted = if emissivity == 0.0 {
                0.0
            } else {
                (emissivity / extinction) * (1.0 - exp_neg)
            };
            (exp_neg, emitted)
        } else {
            let one_minus_exp = -(-tau).exp_m1();
            let emitted = if emissivity == 0.0 {
                0.0
            } else {
                emissivity * length_cm * (one_minus_exp / tau)
            };
            (1.0 - one_minus_exp, emitted)
        };
        Self {
            optical_depth: tau,
            transmission,
            emitted,
        }
    }

    /// Segment optical depth $\tau = \alpha_{\nu} L$.
    #[must_use]
    #[inline]
    pub const fn optical_depth(self) -> f64 {
        self.optical_depth
    }

    /// Segment transmittance $e^{-\tau}$.
    #[must_use]
    #[inline]
    pub const fn transmission(self) -> f64 {
        self.transmission
    }

    /// Self-emitted specific intensity leaving the segment.
    #[must_use]
    #[inline]
    pub const fn emitted(self) -> f64 {
        self.emitted
    }

    /// Applies $I_{\mathrm{out}}=I_{\mathrm{in}}\exp(-\tau)+I_{\mathrm{emit}}$.
    /// Incident and returned specific intensities share the source function's units.
    #[must_use]
    pub fn advance(self, incident: f64) -> f64 {
        if self.optical_depth <= 700.0 {
            incident.mul_add(self.transmission, self.emitted)
        } else {
            transmitted_intensity(incident, self.optical_depth) + self.emitted
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ContinuumCoefficients, ContinuumSegment};
    use crate::transfer::piecewise_constant_step;

    #[test]
    fn continuum_segment_from_emissivity_matches_piecewise_constant_across_regimes() {
        let length = 2.5e13;
        let incident = 1.7e-16;
        let source = 3.2e-15;

        // Zero-extinction limit.
        let thin = ContinuumSegment::from_emissivity(1.2e-28, 0.0, length);
        assert_eq!(thin.transmission(), 1.0);
        assert_eq!(thin.emitted(), 1.2e-28 * length);
        assert_eq!(
            thin.advance(incident),
            piecewise_constant_step(incident, 1.2e-28, 0.0, length)
        );

        // Taylor (tau <= 1e-4), moderate (1e-4 < tau <= 1), thick (1 < tau <= 700), opaque (tau > 700).
        for tau in [1e-6, 1e-4, 0.3, 1.0, 4.5, 1000.0] {
            let ext = tau / length;
            let em = source * ext;
            let seg = ContinuumSegment::from_emissivity(em, ext, length);
            let direct = piecewise_constant_step(incident, em, ext, length);
            let via_coeff = ContinuumSegment::new(
                ContinuumCoefficients {
                    extinction: ext,
                    source_function: source,
                },
                length,
            )
            .advance(incident);
            let got = seg.advance(incident);
            assert!(
                (got - direct).abs() <= 1e-14 * direct.abs().max(1e-300),
                "tau={tau}: got={got}, direct={direct}"
            );
            assert!(
                (got - via_coeff).abs() <= 1e-14 * via_coeff.abs().max(1e-300),
                "tau={tau}: got={got}, via_coeff={via_coeff}"
            );
        }
    }
}
