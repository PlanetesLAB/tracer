use tracer::species::h2_spin_densities_gerlich;

#[test]
fn h2_spin_densities_gerlich_covers_all_temperature_regimes() {
    let cold = h2_spin_densities_gerlich(1.0, 5.0);
    assert!((cold.ortho / cold.para - 1e-3).abs() < 1e-15);
    assert!((cold.ortho + cold.para - 1.0).abs() < 1e-15);

    let low = h2_spin_densities_gerlich(2.0, 20.0);
    let expected_low = 9.35 * (-169.4_f64 / 20.0).exp();
    assert!((low.ortho / low.para - expected_low).abs() < 1e-12);
    assert!((low.ortho + low.para - 2.0).abs() < 1e-15);

    let mid = h2_spin_densities_gerlich(1.0, 200.0);
    assert!((mid.ortho / mid.para - f64::midpoint(2.774, 2.8929)).abs() < 1e-12);

    let hot = h2_spin_densities_gerlich(4.0, 400.0);
    assert!((hot.ortho - 3.0).abs() < 1e-15);
    assert!((hot.para - 1.0).abs() < 1e-15);
}
