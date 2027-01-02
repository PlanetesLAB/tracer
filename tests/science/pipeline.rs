use std::io::Cursor;

use codata::aliases::C_CGS;
use planetes_ext::physics::Blackbody;
use planetes_ext::types::RVector;
use spectre::database::lamda::LamdaData;
use spectre::spectrum::{FluxUnit, SpectralUnit};
use spectre::spectrum::{SpectralAxis, Spectrum};

use tracer::excitation::{EscapeGeometry, ExcitationMethod};
use tracer::line::DopplerProfile;
use tracer::line::{BlendedRay, BlendedRaySegment, DopplerWidth, VelocityLineComponent};
use tracer::line::{trace_blended_lines, transmit_stellar_spectrum};
use tracer::observable::ChannelMap;
use tracer::observable::{flux_density, frequency_passband, sample_channel_velocity};
use tracer::radiation::ContinuumCoefficients;
use tracer::species::FrequencyConvention;
use tracer::species::Species;
use tracer::species::h2_spin_densities;

use crate::SYNTHETIC_LAMDA;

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
