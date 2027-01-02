use tracer::observable::ChannelMap;
use tracer::observable::ObservableError;

#[test]
fn channel_map_accumulates_signed_intensities_and_rejects_nan() {
    let mut map = ChannelMap::new([2, 1], 4.0).unwrap();
    map.add_ray([0, 0], -3.0, 2.0).unwrap();
    map.add_ray([0, 0], 1.0, 2.0).unwrap();
    map.add_ray([1, 0], -2.0, 4.0).unwrap();

    assert!((map.intensities()[[0, 0]] - (-1.0)).abs() < 1e-15);
    assert!((map.intensities()[[0, 1]] - (-2.0)).abs() < 1e-15);

    let distance = 10.0;
    let expected_flux = (-4.0 - 8.0) / (distance * distance);
    assert!((map.flux_density(distance) - expected_flux).abs() < 1e-15);

    assert!(matches!(
        map.add_ray([0, 0], f64::NAN, 1.0),
        Err(ObservableError::UnrepresentablePixelIntensity)
    ));
}
