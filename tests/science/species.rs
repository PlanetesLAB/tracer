use std::io::Cursor;

use planetes_ext::physics::Blackbody;
use spectre::database::lamda::LamdaData;

use tracer::excitation::EscapeGeometry;
use tracer::line::DopplerWidth;
use tracer::observable::ChannelMap;
use tracer::species::FrequencyConvention;
use tracer::species::Species;
use tracer::species::{h2_spin_densities, h2_spin_densities_gerlich};

use crate::SYNTHETIC_LAMDA;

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

#[test]
fn species_net_radiative_cooling_and_signed_channel_map() {
    let lamda = LamdaData::from_reader(Cursor::new(SYNTHETIC_LAMDA)).unwrap();
    let species = Species::from_lamda(&lamda, FrequencyConvention::EnergyGap).unwrap();
    let h2 = h2_spin_densities(1e4, 50.0);
    let collisions = species.collision_rate_matrix(50.0, &[("p-H2", h2.para), ("o-H2", h2.ortho)]);
    let width = DopplerWidth::from_b(3.0e4).unwrap();
    let cmb = Blackbody::new(2.725);
    let eq = species
        .escape_probability_equilibrium(
            &collisions,
            |nu| cmb.b_nu(nu),
            1e16,
            width,
            EscapeGeometry::PlaneParallelSlab,
        )
        .unwrap();

    let cooling = species
        .net_radiative_cooling(
            eq.populations.as_slice().unwrap(),
            |nu| cmb.b_nu(nu),
            Some((
                eq.optical_depths.as_slice().unwrap(),
                EscapeGeometry::PlaneParallelSlab,
            )),
        )
        .unwrap();
    assert!(cooling > 0.0);

    let mut map = ChannelMap::new([2, 1], 1e26).unwrap();
    map.add_ray([0, 0], -5e-16, 1e26).unwrap();
    map.add_ray([1, 0], 2e-16, 1e26).unwrap();
    assert!(map.flux_density(1e20) < 0.0);
}
