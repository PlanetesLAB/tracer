//! End-to-end integration tests for molecular excitation, line radiative
//! transfer, and spectral synthesis with `spectre`.

use std::io::Cursor;
use std::num::NonZeroUsize;

use codata::aliases::C_CGS;
use planetes_ext::physics::Blackbody;
use planetes_ext::physics::photon_occupation;
use planetes_ext::types::{RMatrix, RVector};
use spectre::database::hitran::Transition as HitranTransition;
use spectre::database::lamda::LamdaData;
use spectre::database::{Energy, Level, PartitionFunction};
use spectre::spectrum::{FluxUnit, SpectralUnit};
use spectre::spectrum::{SpectralAxis, Spectrum};

use tracer::excitation::{AliTransition, RadiativeCoupling};
use tracer::excitation::{EscapeGeometry, ExcitationError, ExcitationMethod, IterationMethod};
use tracer::excitation::{lambda_iteration, statistical_equilibrium};
use tracer::line::{
    BlendedRay, BlendedRaySegment, DopplerWidth, FrequencyLineComponent, LineCoefficients,
    VelocityLineComponent,
};
use tracer::line::{DopplerProfile, LineError, SubdivisionMethod};
use tracer::line::{
    resonance_subdivision, trace_blended_lines, transmit_stellar_spectrum,
    uniform_velocity_subdivision,
};
use tracer::observable::ChannelMap;
use tracer::observable::ObservableError;
use tracer::observable::{flux_density, frequency_passband, sample_channel_velocity};
use tracer::radiation::RadiationError;
use tracer::radiation::galactic_isrf;
use tracer::radiation::{ContinuumCoefficients, TabulatedRadiationField};
use tracer::species::Species;
use tracer::species::h2_spin_densities;
use tracer::species::{FrequencyConvention, SpeciesError};
use tracer::transfer::{CharacteristicSweep, PolynomialUpwindInterpolation, UpwindInterpolation};
use tracer::transfer::{EmissionLimit, FormalTransferMethod, TransferError};
use tracer::transfer::{
    linear_short_characteristic, mean_segment_intensity, parabolic_short_characteristic,
    piecewise_constant_step, successive_scattering_orders,
};

const SYNTHETIC_LAMDA: &str = "\
!MOLECULE
CO-test
!MOLECULAR WEIGHT
28.0
!NUMBER OF ENERGY LEVELS
4
!LEVEL + ENERGIES(cm^-1) + WEIGHT + J
1    0.000000    1.0    0
2    3.845033    3.0    1
3   11.534920    5.0    2
4   23.069513    7.0    3
!NUMBER OF RADIATIVE TRANSITIONS
3
!TRANS + UP + LOW + EINSTEINA(s^-1) + FREQ(GHz) + E_u(K)
1    2    1    7.203e-8    115.2712018    5.53
2    3    2    6.910e-7    230.5380000   16.60
3    4    3    2.497e-6    345.7959899   33.19
!NUMBER OF COLL PARTNERS
2
!COLLISIONS BETWEEN
2 CO-test with p-H2
!NUMBER OF COLL TRANS
3
!NUMBER OF COLL TEMPS
2
!COLL TEMPS
10.0  100.0
!TRANS + UP + LOW + COLLRATES(cm^3 s^-1)
1    2    1    3.3e-11   3.6e-11
2    3    2    6.1e-11   6.8e-11
3    4    3    7.2e-11   8.0e-11
!COLLISIONS BETWEEN
3 CO-test with o-H2
!NUMBER OF COLL TRANS
3
!NUMBER OF COLL TEMPS
2
!COLL TEMPS
10.0  100.0
!TRANS + UP + LOW + COLLRATES(cm^3 s^-1)
1    2    1    3.4e-11   3.8e-11
2    3    2    6.3e-11   7.0e-11
3    4    3    7.5e-11   8.3e-11
";

#[test]
fn lamda_to_excitation_to_channel_map_to_spectre_spectrum() {
    let lamda = LamdaData::from_reader(Cursor::new(SYNTHETIC_LAMDA)).unwrap();
    let species = Species::from_lamda(&lamda, FrequencyConvention::EnergyGap).unwrap();
    assert_eq!(species.name(), "CO-test");
    assert_eq!(species.levels().len(), 4);
    assert_eq!(species.transitions().len(), 3);
    assert_eq!(
        species.partner_names().collect::<Vec<_>>(),
        vec!["o-H2", "p-H2"]
    );

    let temperature_k = 40.0;
    let h2 = h2_spin_densities(1e5, temperature_k);
    assert!((h2.para + h2.ortho - 1e5).abs() <= 1e-10 * 1e5);
    assert!(h2.ortho > 0.0 && h2.para > 0.0);

    let collisions = species.collision_rate_matrix(
        temperature_k,
        &[("p-H2", h2.para), ("o-H2", h2.ortho), ("He", 1.5e4)],
    );
    let width = DopplerWidth::from_b(3.0e4).unwrap();
    let cmb = Blackbody::new(2.725);
    let column = 1e16;

    // Exercise automatic method selection alongside explicit solve.
    let c_over_a = collisions[[1, 0]] / species.transitions()[0].einstein_a;
    assert_eq!(
        ExcitationMethod::select(c_over_a, 1.0),
        ExcitationMethod::EscapeProbability
    );
    assert_eq!(
        ExcitationMethod::select(c_over_a, 5.0),
        ExcitationMethod::Lte
    );
    let eq = species
        .escape_probability_equilibrium(
            &collisions,
            |nu| cmb.b_nu(nu),
            column,
            width,
            EscapeGeometry::UniformSphere,
        )
        .unwrap();
    assert!((eq.populations.sum() - 1.0).abs() < 1e-13);

    // At n(H2) = 1e5 cm^-3 (well above n_crit for CO 1-0), populations approach LTE.
    let lte = species.lte_populations(temperature_k);
    let pops = eq.populations.as_slice().unwrap();
    assert!((pops[0] - lte[0]).abs() < 0.03);
    assert!(eq.optical_depths[0] > 0.0);

    // Evaluate slab observables directly from the prepared Species.
    let nu_10 = species.transitions()[0].frequency_hz;
    let obs = species
        .slab_line_observables(0, pops, column, width, cmb.b_nu(nu_10))
        .unwrap();
    assert!(obs.optical_depth > 0.0);
    assert!(obs.radiation_temperature > 0.0);
    assert!(obs.surface_flux > 0.0);
    assert!(obs.excitation_temperature.unwrap() > 2.725);

    let line_center = species
        .line_coefficients(0, pops, 1e-4 * 1e5, width)
        .unwrap();
    let continuum = ContinuumCoefficients {
        extinction: 1e-17,
        source_function: Blackbody::new(temperature_k).b_nu(nu_10),
    };
    let component = [VelocityLineComponent {
        center: line_center,
        width,
        velocity_offset: 0.0,
    }];
    let segments = [BlendedRaySegment {
        components: &component,
        continuum,
        projected_velocity: 1.5e4,
        length: 1e15,
    }];
    let ray = BlendedRay::new(&segments);
    let profile = DopplerProfile::Analytic;

    let (freqs_hz, df_hz) = frequency_passband(nu_10, 2.0e5, 41).unwrap();
    assert!(df_hz > 0.0);
    let pixel_area = (1.5e13_f64).powi(2);
    let distance_cm = 100.0 * 3.085_677_581_491_367e18;
    let mut channel_fluxes = Vec::with_capacity(freqs_hz.len());

    for &nu in &freqs_hz {
        let v_chan = C_CGS * (nu - nu_10) / nu_10;
        let v_sample = sample_channel_velocity(v_chan, 0.0, 0.5);
        let intensity = ray.trace(cmb.b_nu(nu_10), v_sample, &profile);
        let uncached = trace_blended_lines(cmb.b_nu(nu_10), v_sample, &segments, &profile);
        assert!((intensity - uncached).abs() <= 1e-13 * uncached.max(1e-30));

        // Direct stellar attenuation through foreground dust+line slab.
        let stellar = transmit_stellar_spectrum(1e-10, v_sample, &segments, &profile);
        assert!(stellar > 0.0 && stellar <= 1e-10);

        let mut map = ChannelMap::new([2, 2], pixel_area).unwrap();
        map.add_ray([0, 0], intensity, pixel_area).unwrap();
        map.add_ray([1, 1], intensity, pixel_area).unwrap();
        let f_nu = map.flux_density(distance_cm);
        let direct_f_nu = flux_density(&[(intensity, 2.0 * pixel_area)], distance_cm);
        assert!((f_nu - direct_f_nu).abs() <= 1e-14 * f_nu.max(1e-40));
        channel_fluxes.push(f_nu);
    }

    // Subtract edge continuum and pass into `spectre::spectrum::Spectrum`.
    let cont_flux = channel_fluxes[0];
    let excess: RVector = channel_fluxes.iter().map(|&f| f - cont_flux).collect();
    let axis = SpectralAxis::from_centers(RVector::from_vec(freqs_hz), SpectralUnit::Hz).unwrap();
    let spectrum = Spectrum::new(axis, excess, FluxUnit::ErgPerSPerCm2PerHz).unwrap();

    assert!(spectrum.integrated_flux().unwrap().value > 0.0);
    let centroid = spectrum.centroid().unwrap().unwrap();
    let expected_center_hz = nu_10 * (1.0 + 1.5e4 / C_CGS);
    assert!((centroid.value - expected_center_hz).abs() < 0.25 * df_hz);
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

#[test]
fn hitran_lte_slab_to_spectre_spectrum_obeys_planck_saturation() {
    let partition =
        PartitionFunction::new(vec![(100.0, 50.0), (500.0, 250.0), (1000.0, 500.0)]).unwrap();
    let transitions = [
        HitranTransition {
            molecule_id: 2,
            isotopologue_id: 1,
            wavenumber_cm_inv: 667.38,
            line_strength: 0.0,
            einstein_a: 1.35,
            gamma_air: 0.0,
            gamma_self: 0.0,
            lower_energy: Energy::from_wavenumber_cm_inv(100.0),
            n_air: 0.0,
            delta_air: 0.0,
            global_upper: String::new(),
            global_lower: String::new(),
            local_upper: String::new(),
            local_lower: String::new(),
            uncertainty_indices: String::new(),
            reference_indices: String::new(),
            line_mixing_flag: ' ',
            upper_weight: 11.0,
            lower_weight: 9.0,
        },
        HitranTransition {
            molecule_id: 2,
            isotopologue_id: 1,
            wavenumber_cm_inv: 667.40,
            line_strength: 0.0,
            einstein_a: 1.40,
            gamma_air: 0.0,
            gamma_self: 0.0,
            lower_energy: Energy::from_wavenumber_cm_inv(140.0),
            n_air: 0.0,
            delta_air: 0.0,
            global_upper: String::new(),
            global_lower: String::new(),
            local_upper: String::new(),
            local_lower: String::new(),
            uncertainty_indices: String::new(),
            reference_indices: String::new(),
            line_mixing_flag: ' ',
            upper_weight: 13.0,
            lower_weight: 11.0,
        },
    ];

    let temperature_k = 400.0;
    let width = DopplerWidth::from_b(1.0e5).unwrap();
    let density = 1e14;
    let slab_length = 1e10;

    let components: Vec<FrequencyLineComponent> = transitions
        .iter()
        .map(|t| FrequencyLineComponent {
            rest_frequency_hz: C_CGS * t.wavenumber_cm_inv,
            center: LineCoefficients::from_hitran_lte(t, temperature_k, &partition, density, width)
                .unwrap(),
            width,
        })
        .collect();

    let nu0 = C_CGS * 667.39;
    let freqs: Vec<f64> = (-40..=40).map(|i| nu0 + f64::from(i) * 5e7).collect();
    let coeffs = DopplerProfile::Analytic
        .blended_coefficients_on_grid(&components, &freqs, 0.0)
        .unwrap();
    let intensities: RVector = coeffs
        .iter()
        .map(|c| piecewise_constant_step(0.0, c.emissivity, c.absorption, slab_length))
        .collect();

    let planck = Blackbody::new(temperature_k).b_nu(nu0);
    let peak = intensities.iter().copied().fold(0.0_f64, f64::max);
    assert!((peak - planck).abs() < 1e-3 * planck);

    let axis = SpectralAxis::from_centers(RVector::from_vec(freqs), SpectralUnit::Hz).unwrap();
    let spectrum = Spectrum::new(axis, intensities, FluxUnit::ErgPerSPerCm2PerHzPerSr).unwrap();
    assert!(spectrum.integrated_flux().unwrap().value > 0.0);
}

fn two_cell_ali_sweep(
    pops: &[RVector],
    nu: f64,
    a_ul: f64,
    n_mol: f64,
    cell_length: f64,
    bg_j: f64,
    width: DopplerWidth,
) -> Vec<Vec<AliTransition>> {
    let coeffs: Vec<LineCoefficients> = pops
        .iter()
        .map(|p| {
            LineCoefficients::from_populations(nu, a_ul, 3.0, n_mol * p[1], n_mol * p[0], width)
        })
        .collect();
    let mut j_bar = [0.0; 2];
    let mut i_pos = bg_j;
    for (idx, c) in coeffs.iter().enumerate() {
        j_bar[idx] += 0.5 * mean_segment_intensity(i_pos, c.emissivity, c.absorption, cell_length);
        i_pos = piecewise_constant_step(i_pos, c.emissivity, c.absorption, cell_length);
    }
    let mut i_neg = bg_j;
    for (idx, c) in coeffs.iter().enumerate().rev() {
        j_bar[idx] += 0.5 * mean_segment_intensity(i_neg, c.emissivity, c.absorption, cell_length);
        i_neg = piecewise_constant_step(i_neg, c.emissivity, c.absorption, cell_length);
    }
    coeffs
        .iter()
        .enumerate()
        .map(|(idx, c)| {
            let tau = c.absorption * cell_length;
            let escape = if tau == 0.0 {
                1.0
            } else {
                -(-tau).exp_m1() / tau
            };
            let source = if c.absorption > 0.0 {
                c.emissivity / c.absorption
            } else {
                0.0
            };
            let j_eff = (j_bar[idx] - (1.0 - escape) * source).max(0.0);
            vec![AliTransition {
                upper: 1,
                lower: 0,
                einstein_a: a_ul,
                escape_fraction: escape,
                effective_occupation: photon_occupation(nu, j_eff),
            }]
        })
        .collect()
}

#[test]
fn nonlocal_diagonal_ali_with_ng_acceleration() {
    let levels = [
        Level {
            energy: Energy::from_wavenumber_cm_inv(0.0),
            weight: 1.0,
        },
        Level {
            energy: Energy::from_wavenumber_cm_inv(10.0),
            weight: 3.0,
        },
    ];
    let nu = C_CGS * 10.0;
    let a_ul = 1e-4;
    let c_ul = 1e-6;
    let c_lu = c_ul * 3.0 * (-codata::SECOND_RADIATION_CONSTANT_CGS * 10.0 / 30.0).exp();
    let mut coll = RMatrix::zeros((2, 2));
    coll[[1, 0]] = c_ul;
    coll[[0, 1]] = c_lu;

    let bg_j = Blackbody::new(2.725).b_nu(nu);
    let thin = statistical_equilibrium(
        &levels,
        &coll,
        &[RadiativeCoupling {
            upper: 1,
            lower: 0,
            einstein_a: a_ul,
            photon_occupation: photon_occupation(nu, bg_j),
        }],
    )
    .unwrap();

    let method = IterationMethod::select(50.0, c_ul / (a_ul + c_ul));
    assert_eq!(
        method,
        IterationMethod::DiagonalAli {
            ng_interval: NonZeroUsize::new(8)
        }
    );
    let collisions = [coll.clone(), coll];
    let width = DopplerWidth::from_b(1e5).unwrap();
    let solution = lambda_iteration(
        &levels,
        &collisions,
        vec![thin.clone(), thin],
        |pops| Ok(two_cell_ali_sweep(pops, nu, a_ul, 1e4, 1e14, bg_j, width)),
        1e-9,
        200,
        method.ng_interval(),
    )
    .unwrap();
    assert!(solution.iterations < 200);
    assert!((solution.populations[0][1] - solution.populations[1][1]).abs() < 1e-8);
}

#[test]
fn short_characteristics_subdivision_and_scattering_orders() {
    let width = DopplerWidth::from_b(1e5).unwrap();
    assert_eq!(
        FormalTransferMethod::select(1.0, true),
        FormalTransferMethod::Parabolic(EmissionLimit::Unattenuated)
    );
    assert_eq!(
        SubdivisionMethod::select(12.0, 1.0),
        SubdivisionMethod::Resonance
    );
    let uniform: Vec<_> = uniform_velocity_subdivision(10.0, 0.0, 2e5, &[width], 2e4)
        .unwrap()
        .collect();
    assert!(uniform.len() > 1);
    let res: Vec<_> = resonance_subdivision(0.0, 5e5, 2.5e5, width, width).collect();
    assert!(res.len() > 2);

    let c0 = LineCoefficients {
        emissivity: 2.0,
        absorption: 1.0,
    };
    let lin = linear_short_characteristic(0.5, &c0, &c0, 1.0, EmissionLimit::Unbounded);
    let par =
        parabolic_short_characteristic(0.5, [&c0, &c0, &c0], [1.0, 1.0], EmissionLimit::Unbounded);
    assert!((lin - par).abs() < 1e-12);

    let mut sweep = CharacteristicSweep::new(vec![Some(0.5), None]);
    let val = sweep
        .advance_parabolic(
            1,
            &[1.0],
            &[c0, c0],
            Some((1.0, &c0)),
            EmissionLimit::Unbounded,
            |_, vals| Ok(vals[0]),
        )
        .unwrap();
    assert!((val - par).abs() < 1e-12);

    let interp = UpwindInterpolation::linear([0.5, 0.5, 0.5]);
    assert!((interp.intensity([[[2.0; 2]; 2]; 2]) - 2.0).abs() < 1e-15);
    let poly = PolynomialUpwindInterpolation::new([0.0, 1.0, 2.0, 3.0], 1.5, 0.5, [0.0, 1.0], 0.5)
        .unwrap();
    assert!((poly.intensity([[[3.0; 2]; 2]; 4]) - 3.0).abs() < 1e-14);

    let total = successive_scattering_orders(
        vec![1.0, 2.0],
        |prev, next| {
            for (dst, &src) in next.iter_mut().zip(prev) {
                *dst = 0.5 * src;
            }
            Ok(())
        },
        1e-12,
        100,
    )
    .unwrap();
    assert!((total[0] - 2.0).abs() < 1e-10);
    assert!((total[1] - 4.0).abs() < 1e-10);
}

#[test]
fn typed_error_enums_report_structured_failures() {
    assert!(matches!(
        Species::from_lamda(&LamdaData::default(), FrequencyConvention::EnergyGap),
        Err(SpeciesError::EmptyLevels)
    ));
    assert!(matches!(
        statistical_equilibrium(&[], &RMatrix::zeros((0, 0)), &[]),
        Err(ExcitationError::InvalidLevelMatrix { levels: 0, .. })
    ));
    assert!(matches!(
        TabulatedRadiationField::new(&[-1.0, 1.0], &[1.0, 1.0]),
        Err(RadiationError::InvalidSample)
    ));
    assert!(matches!(
        DopplerWidth::from_b(0.0),
        Err(LineError::InvalidDopplerWidth(_))
    ));
    assert!(matches!(
        PolynomialUpwindInterpolation::new([0.0, 1.0], 0.5, 0.5, [0.0, 1.0], 0.5),
        Err(TransferError::UnsupportedPolynomialStencil {
            position: 2,
            azimuth: 2
        })
    ));
    assert!(matches!(
        frequency_passband(1e11, 1e5, 1),
        Err(ObservableError::TooFewPassbandPoints(1))
    ));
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
