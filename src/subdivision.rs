//! Spatial sampling of a ray segment with a changing projected velocity.

use std::iter::once;

use anyhow::Result;
use anyhow::ensure;

use crate::line::DopplerWidth;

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
/// Requires finite endpoint velocities, nonnegative finite length, positive
/// finite profile resolution, at least one width, and a count that fits in a
/// 32-bit unsigned integer.
pub fn uniform_velocity_subdivision(
    length: f64,
    entrance_velocity: f64,
    exit_velocity: f64,
    widths: &[DopplerWidth],
    profile_resolution: f64,
) -> Result<impl Iterator<Item = (f64, f64)> + use<>> {
    ensure!(
        length.is_finite() && length >= 0.0,
        "invalid segment length"
    );
    ensure!(
        entrance_velocity.is_finite() && exit_velocity.is_finite(),
        "invalid endpoint velocity"
    );
    ensure!(
        profile_resolution.is_finite() && profile_resolution > 0.0,
        "invalid profile resolution"
    );
    ensure!(!widths.is_empty(), "missing Doppler width");
    let narrowest = widths.iter().map(|w| w.b()).fold(f64::INFINITY, f64::min);
    let span = (exit_velocity - entrance_velocity).abs();
    let scaled_span = span * 5.0;
    let width_steps = if scaled_span.is_finite() {
        scaled_span / narrowest
    } else {
        (span / narrowest) * 5.0
    };
    let requested = width_steps.floor().max(1.0);
    let cap = (span / profile_resolution).floor() + 1.0;
    let count = requested.min(cap);
    ensure!(
        count <= f64::from(u32::MAX),
        "velocity subdivision count exceeds supported range"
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
/// # Errors
///
/// Requires finite velocities and a representable projected velocity difference.
pub fn resonance_subdivision(
    entrance_velocity: f64,
    exit_velocity: f64,
    channel_velocity: f64,
    entrance_width: DopplerWidth,
    exit_width: DopplerWidth,
) -> Result<impl Iterator<Item = f64>> {
    let span = exit_velocity - entrance_velocity;
    ensure!(
        span.is_finite() && channel_velocity.is_finite(),
        "invalid resonance velocity"
    );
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
    Ok(once(0.0).chain(interior).chain(once(1.0)))
}
