use tracer::radiation::{ContinuumCoefficients, ContinuumSegment};
use tracer::transfer::piecewise_constant_step;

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
