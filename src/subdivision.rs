//! Spatial sampling of a ray segment with a changing projected velocity.

use std::iter::once;

use anyhow::Result;
use anyhow::ensure;

use crate::line::DopplerWidth;

/// Spatial subdivision strategy selected for a moving-gas ray segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubdivisionMethod {
    /// Single unsplit segment evaluated at its midpoint.
    None,
    /// Equal-length subsegments ([`uniform_velocity_subdivision`]).
    Uniform,
    /// Channel-centred refinement around resonance ([`resonance_subdivision`]).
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
/// profile. All velocities are in $\mathrm{cm\,s^{-1}}$ and the length is in cm.
///
/// Returns pairs of (midpoint fraction, subsegment length) in propagation order.
/// Evaluate the local velocity field at each midpoint. The endpoint velocities
/// determine the count and need not describe a linear velocity field.
///
/// With $D=|v_{\rm exit}-v_{\rm entrance}|$, the width criterion gives
/// $\max(1,\lfloor 5D/b_{\min}\rfloor)$ samples, capped at
/// $1+\lfloor D/\Delta v_{\rm profile}\rfloor$. Equal endpoint velocities give
/// one sample, including for a field with an unresolved interior extremum.
///
/// # Errors
///
/// An empty width list gives one segment. Returns an error if the sampling count exceeds $2^{32}-1$.
pub fn uniform_velocity_subdivision(
    length: f64,
    entrance_velocity: f64,
    exit_velocity: f64,
    widths: &[DopplerWidth],
    profile_resolution: f64,
) -> Result<impl Iterator<Item = (f64, f64)> + use<>> {
    let narrowest = widths.iter().map(|w| w.b()).fold(f64::INFINITY, f64::min);
    let span = (exit_velocity - entrance_velocity).abs();
    let width_steps = (span / narrowest) * 5.0;
    let requested = width_steps.floor().max(1.0);
    let cap = (span / profile_resolution).floor() + 1.0;
    let count = requested.min(cap);
    ensure!(
        (1.0..=f64::from(u32::MAX)).contains(&count),
        "invalid velocity span or unsupported subdivision count"
    );
    let step = length / count;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let bins = count as u32;
    Ok((0..bins).map(move |i| ((f64::from(i) + 0.5) / count, step)))
}

/// Returns fractional positions along a ray segment for a single observer channel.
/// The projected velocity varies linearly between the endpoints. Channel and
/// projected velocities use the same sign convention and units ($\mathrm{cm\,s^{-1}}$).
///
/// With $b$ the arithmetic mean of the endpoint Doppler widths, refinement
/// requires $|\Delta v|>b/6$. Within three widths of resonance the sampling
/// interval corresponds to $b/5$ in velocity. The grid is clipped to the
/// segment, always retaining both endpoints. Adjacent positions bound one
/// transfer step; interpolate local quantities at each position.
///
pub fn resonance_subdivision(
    entrance_velocity: f64,
    exit_velocity: f64,
    channel_velocity: f64,
    entrance_width: DopplerWidth,
    exit_width: DopplerWidth,
) -> impl Iterator<Item = f64> {
    let span = exit_velocity - entrance_velocity;
    let width = entrance_width.b().midpoint(exit_width.b());
    let (centre, scale) = if span.abs() / width > 1.0 / 6.0 {
        (
            (channel_velocity - entrance_velocity) / span,
            width / span.abs(),
        )
    } else {
        (0.0, 0.0)
    };
    let overlaps = scale > 0.0 && centre + 3.0 * scale > 0.0 && centre - 3.0 * scale < 1.0;
    let count = if overlaps { 31 } else { 0 };
    let mut previous = 0.0;
    let interior = (0..count).filter_map(move |i| {
        let offset = (f64::from(i) - 15.0) / 5.0;
        let position = offset.mul_add(scale, centre);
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
    use super::SubdivisionMethod;

    #[test]
    fn subdivision_selector_follows_velocity_shear_regimes() {
        assert_eq!(
            SubdivisionMethod::select(0.1e5, 1.0e5),
            SubdivisionMethod::None
        );
        assert_eq!(
            SubdivisionMethod::select(2.0e5, 1.0e5),
            SubdivisionMethod::Uniform
        );
        assert_eq!(
            SubdivisionMethod::select(15.0e5, 1.0e5),
            SubdivisionMethod::Resonance
        );
    }
}
