//! Dust continuum at the wavelength of a line.

use anyhow::Result;
use anyhow::ensure;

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
        ensure!(
            lower > 0.0
                && upper.is_finite()
                && lower < upper
                && (lower..=upper).contains(&wavelength),
            "invalid wavelength interval or target"
        );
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
