use spectre::database::lamda::LamdaData;

use tracer::excitation::ExcitationMethod;
use tracer::line::DopplerWidth;
use tracer::species::FrequencyConvention;
use tracer::species::Species;

const SAMPLE_LAMDA: &str = "\
!MOLECULE
CO
!MOLECULAR WEIGHT
28.0
!NUMBER OF ENERGY LEVELS
2
!LEVEL + ENERGIES(cm^-1) + WEIGHT + J
1 0.0 1.0 0
2 3.845 3.0 1
!NUMBER OF RADIATIVE TRANSITIONS
1
!TRANS + UP + LOW + EINSTEINA(s^-1) + FREQ(GHz) + E_u(K)
1 2 1 7.203e-8 115.2712 5.53
!NUMBER OF COLL PARTNERS
1
!COLLISIONS BETWEEN
1 H2
!NUMBER OF COLL TRANS
2
!NUMBER OF COLL TEMPS
2
!COLL TEMPS
10.0 100.0
!TRANS + UP + LOW + COLLRATES(cm^3 s^-1)
1 2 1 3.0e-11 4.0e-11
2 1 2 9.9e-10 9.9e-10
";

#[test]
fn from_lamda_drops_inverted_collisions_and_exposes_labels_and_einstein_b() {
    let lamda = LamdaData::from_reader(SAMPLE_LAMDA.as_bytes()).unwrap();
    let species = Species::from_lamda(&lamda, FrequencyConvention::Tabulated).unwrap();

    assert_eq!(species.level_labels(), &["0", "1"]);
    assert!(species.has_any_partner(&[("H2", 1e4)]));
    assert!(!species.has_any_partner(&[("H2", 0.0), ("He", 1e4)]));

    // Inverted row (1 -> 2, E_up < E_low) must be dropped rather than amplifying C[1,0].
    let c = species.collision_rate_matrix(10.0, &[("H2", 1.0)]);
    assert!((c[[1, 0]] - 3.0e-11).abs() < 1e-24);

    let b_ul = species.transitions()[0].einstein_b_ul();
    let b_lu = species.einstein_b_lu(0).unwrap();
    assert!((b_lu - 3.0 * b_ul).abs() < 1e-12 * b_lu);
}

#[test]
fn select_excitation_method_tracks_density_and_optical_depth_regimes() {
    let lamda = LamdaData::from_reader(SAMPLE_LAMDA.as_bytes()).unwrap();
    let species = Species::from_lamda(&lamda, FrequencyConvention::Tabulated).unwrap();
    let lte = species.lte_populations(50.0);
    let width = DopplerWidth::from_b(2.0e4).unwrap();

    let c_high = species.collision_rate_matrix(50.0, &[("H2", 1e9)]);
    assert_eq!(
        species.select_excitation_method(&c_high, &lte, 1e-3, 1e10, width, &[0]),
        ExcitationMethod::Lte
    );

    let c_low = species.collision_rate_matrix(50.0, &[("H2", 1e1)]);
    assert_eq!(
        species.select_excitation_method(&c_low, &lte, 1e-8, 1e10, width, &[0]),
        ExcitationMethod::OpticallyThin
    );
    assert_eq!(
        species.select_excitation_method(&c_low, &lte, 1e3, 1e16, width, &[0]),
        ExcitationMethod::EscapeProbability
    );
}
