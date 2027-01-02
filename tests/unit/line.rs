use tracer::line::SubdivisionMethod;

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
