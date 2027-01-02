use codata::aliases::C_CGS;
use planetes_ext::physics::Blackbody;
use planetes_ext::types::RVector;
use spectre::database::hitran::Transition as HitranTransition;
use spectre::database::{Energy, PartitionFunction};
use spectre::spectrum::{FluxUnit, SpectralUnit};
use spectre::spectrum::{SpectralAxis, Spectrum};

use tracer::line::DopplerProfile;
use tracer::line::{DopplerWidth, FrequencyLineComponent, LineCoefficients};
use tracer::transfer::piecewise_constant_step;

#[test]
fn frequency_grid_preserves_per_line_doppler_widths() {
    let width = DopplerWidth::from_b(2.0e5).unwrap();
    let nu_red = C_CGS / 16.0e-4;
    let nu_blue = C_CGS / 13.0e-4;
    let components = [
        FrequencyLineComponent {
            rest_frequency_hz: nu_red,
            center: LineCoefficients {
                emissivity: 1.5,
                absorption: 0.4,
            },
            width,
        },
        FrequencyLineComponent {
            rest_frequency_hz: nu_blue,
            center: LineCoefficients {
                emissivity: 2.5,
                absorption: 0.8,
            },
            width,
        },
    ];
    let dnu_red = nu_red * (width.b() / C_CGS);
    let dnu_blue = nu_blue * (width.b() / C_CGS);
    let grid = [
        nu_red - dnu_red,
        nu_red,
        nu_red + 0.5 * dnu_red,
        nu_blue - dnu_blue,
        nu_blue,
        nu_blue + 0.5 * dnu_blue,
    ];
    let out = DopplerProfile::Analytic
        .blended_coefficients_on_grid(&components, &grid, 0.0)
        .unwrap();
    assert!((out[0].absorption - 0.4 * (-1.0_f64).exp()).abs() < 1e-10);
    assert!((out[1].emissivity - 1.5).abs() < 1e-15);
    assert!((out[2].absorption - 0.4 * (-0.25_f64).exp()).abs() < 1e-10);
    assert!((out[3].absorption - 0.8 * (-1.0_f64).exp()).abs() < 1e-10);
    assert!((out[4].emissivity - 2.5).abs() < 1e-15);
    assert!((out[5].absorption - 0.8 * (-0.25_f64).exp()).abs() < 1e-10);
}

#[test]
fn frequency_grid_shifts_with_gas_velocity_and_supports_tabulated_profile() {
    let width = DopplerWidth::from_b(1.0e5).unwrap();
    let rest = 2.0e13;
    let gas_v = 3.0e5;
    let shifted = rest * (1.0 + gas_v / C_CGS);
    let delta_nu = rest * (width.b() / C_CGS);
    let components = [FrequencyLineComponent {
        rest_frequency_hz: rest,
        center: LineCoefficients {
            emissivity: 3.0,
            absorption: 1.2,
        },
        width,
    }];
    let grid = [
        shifted - 0.4375 * delta_nu,
        shifted,
        shifted + 5.0 * delta_nu,
    ];
    let profile = DopplerProfile::tabulated(0.125, 30).unwrap();
    let out = profile
        .blended_coefficients_on_grid(&components, &grid, gas_v)
        .unwrap();
    let expected_mid = profile.coefficients(&components[0].center, width, -0.4375 * width.b(), 0.0);
    assert!((out[0].absorption - expected_mid.absorption).abs() < 1e-15);
    assert!((out[1].emissivity - 3.0).abs() < 1e-15);
    assert_eq!(out[2].absorption, 0.0);
}

#[test]
fn hitran_lte_obeys_kirchhoff_law_and_matches_from_populations() {
    let transition = HitranTransition {
        molecule_id: 2,
        isotopologue_id: 1,
        wavenumber_cm_inv: 667.38,
        line_strength: 0.0,
        einstein_a: 1.35,
        gamma_air: 0.0,
        gamma_self: 0.0,
        lower_energy: Energy::from_wavenumber_cm_inv(120.5),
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
    };
    let partition = PartitionFunction::new(vec![(100.0, 80.0), (500.0, 500.0)]).unwrap();
    let temperature = 300.0;
    let density = 1e10;
    let width = DopplerWidth::from_b(1.5e5).unwrap();
    let coeff =
        LineCoefficients::from_hitran_lte(&transition, temperature, &partition, density, width)
            .unwrap();

    let nu = C_CGS * transition.wavenumber_cm_inv;
    let planck = Blackbody::new(temperature).b_nu(nu);
    let source_fn = coeff.emissivity / coeff.absorption;
    // `codata::SECOND_RADIATION_CONSTANT_CGS` is tabulated to 10 digits, so
    // Kirchhoff's law against `Blackbody::b_nu` (h*c/k) holds to ~1e-9.
    assert!((source_fn - planck).abs() <= 1e-8 * planck);

    let q = partition.eval(temperature).unwrap();
    let c2 = codata::SECOND_RADIATION_CONSTANT_CGS;
    let e_low = transition.lower_energy.as_wavenumber_cm_inv();
    let e_up = e_low + transition.wavenumber_cm_inv;
    let n_u = density * (transition.upper_weight / q) * (-c2 * e_up / temperature).exp();
    let n_l = density * (transition.lower_weight / q) * (-c2 * e_low / temperature).exp();
    let direct = LineCoefficients::from_populations(
        nu,
        transition.einstein_a,
        transition.upper_weight / transition.lower_weight,
        n_u,
        n_l,
        width,
    );
    assert!((coeff.emissivity - direct.emissivity).abs() <= 1e-14 * direct.emissivity);
    assert!((coeff.absorption - direct.absorption).abs() <= 1e-14 * direct.absorption);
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
