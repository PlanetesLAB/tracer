use tracer::radiation::galactic_isrf;
use tracer::radiation::{ContinuumCoefficients, ContinuumSegment, TabulatedRadiationField};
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

#[test]
fn radiation_fields_and_continuum_interpolation() {
    let nu_10 = 115.271_201_8e9;
    assert!(galactic_isrf(nu_10) > 0.0);
    let tab = TabulatedRadiationField::new(&[1e10, 1e12, 1e14], &[1e-18, 1e-16, 1e-17]).unwrap();
    assert!(tab.mean_intensity(nu_10) > 0.0);
    assert_eq!(tab.mean_intensity(1e9), 0.0);

    let c1 = ContinuumCoefficients {
        extinction: 1e-17,
        source_function: 1e-15,
    };
    let c2 = ContinuumCoefficients {
        extinction: 2e-17,
        source_function: 3e-15,
    };
    let mid = ContinuumCoefficients::interpolate([(1e-4, c1), (2e-4, c2)], 1.5e-4);
    assert!((mid.extinction - 1.5e-17).abs() < 1e-30);
    assert!((mid.source_function - 2e-15).abs() < 1e-29);
}
