use std::f64::consts::PI;

use planetes_ext::physics::photon_occupation;

use tracer::line::SubdivisionMethod;
use tracer::line::{DopplerWidth, LineCoefficients};
use tracer::line::{resonance_subdivision, uniform_velocity_subdivision};
use tracer::radiation::ContinuumEmissivity;
use tracer::species::Transition;
use tracer::transfer::{
    CharacteristicRay, CharacteristicSegment, CharacteristicSweep, ComovingVelocityGrid,
    NonlocalMedium, PolynomialUpwindInterpolation, UpwindInterpolation,
};
use tracer::transfer::{EmissionLimit, FormalTransferMethod};
use tracer::transfer::{
    active_nonlocal_transitions, cell_continuum_mean_intensity, diagonal_ali_step,
    linear_short_characteristic, mean_transmission, parabolic_short_characteristic,
    piecewise_constant_step, spherical_quadrature, successive_scattering_orders,
};

#[test]
fn mean_transmission_covers_thin_moderate_and_opaque_limits() {
    assert_eq!(mean_transmission(0.0), 1.0);
    let tau = 0.25;
    assert!((mean_transmission(tau) - (1.0 - (-tau).exp()) / tau).abs() < 1e-15);
    assert!((mean_transmission(1000.0) - 1e-3).abs() < 1e-18);
}

#[test]
fn diagonal_ali_step_reconstructs_piecewise_constant_intensity() {
    let length = 1.5e13;
    let incident = 2.3e-16;
    let s_cont = 1.1e-15;
    let s_line = 4.7e-15;

    for tau_tot in [1e-6, 0.4, 3.5, 900.0] {
        let a_cont = 0.25 * tau_tot / length;
        let a_line = 0.75 * tau_tot / length;
        let j_cont = s_cont * a_cont;
        let j_line = s_line * a_line;

        let (i_eff, esc) =
            diagonal_ali_step(incident, j_cont, a_cont, j_line, a_line, length, true);
        let lambda_star = 1.0 - esc;
        let reconstructed = lambda_star.mul_add(s_line, i_eff);
        let exact = piecewise_constant_step(incident, j_cont + j_line, a_cont + a_line, length);
        assert!(
            (reconstructed - exact).abs() <= 1e-13 * exact.abs().max(1e-300),
            "tau={tau_tot}: reconstructed={reconstructed}, exact={exact}"
        );

        // Ordinary Lambda iteration fallback (use_ali = false) matches piecewise_constant_step.
        let (i_li, esc_li) =
            diagonal_ali_step(incident, j_cont, a_cont, j_line, a_line, length, false);
        assert_eq!(esc_li, 1.0);
        assert_eq!(i_li, exact);
    }
}

#[test]
fn spherical_quadrature_integrates_sphere_and_handles_symmetry() {
    for (n_polar, n_az, sym) in [(6, 4, true), (4, 8, false)] {
        let dirs = spherical_quadrature(n_polar, n_az, sym);
        assert_eq!(dirs.len(), n_polar * n_az);
        let total_omega: f64 = dirs.iter().map(|d| d.solid_angle).sum();
        assert!((total_omega - 4.0 * PI).abs() < 1e-13);
        for d in &dirs {
            assert!((d.direction.norm() - 1.0).abs() < 1e-14);
            if sym {
                assert!(d.direction.y > 0.0);
            }
        }
    }
}

#[test]
fn cell_continuum_mean_intensity_and_active_transition_filter() {
    let rays = vec![
        CharacteristicRay {
            solid_angle: 2.0 * PI,
            v_self: 0.0,
            self_length_cm: 1e13,
            boundary: 0,
            upstream: vec![CharacteristicSegment {
                cell: 1,
                length_cm: 2e13,
                v_in: 0.0,
                v_mid: 0.0,
                v_out: 0.0,
            }],
        },
        CharacteristicRay {
            solid_angle: 2.0 * PI,
            v_self: 0.0,
            self_length_cm: 1e13,
            boundary: 1,
            upstream: Vec::new(),
        },
    ];

    // Dust-free limit is the solid-angle-weighted boundary average.
    let j_nodust = cell_continuum_mean_intensity(0, &rays, &[], false, &[&[1.0, 2.0], &[3.0, 6.0]]);
    assert!((j_nodust[0] - 2.0).abs() < 1e-14);
    assert!((j_nodust[1] - 4.0).abs() < 1e-14);

    // Isothermal blackbody equilibrium: if boundaries and dust share S = 5.0, J = 5.0.
    let ext = 1e-13;
    let cont = vec![
        ContinuumEmissivity {
            emissivity: 5.0 * ext,
            extinction: ext,
        };
        4
    ];
    let j_iso = cell_continuum_mean_intensity(0, &rays, &cont, true, &[&[5.0, 5.0], &[5.0, 5.0]]);
    assert!((j_iso[0] - 5.0).abs() < 1e-14);
    assert!((j_iso[1] - 5.0).abs() < 1e-14);

    // Active transition filter keeps optically significant transition 1 and drops transition 0.
    let lines = vec![
        LineCoefficients {
            emissivity: 0.0,
            absorption: 1e-30,
        },
        LineCoefficients {
            emissivity: 1e-20,
            absorption: 1e-12,
        },
    ];
    let active = active_nonlocal_transitions(2, &[1e13], &lines, &[1.0, 1.0]);
    assert_eq!(active, vec![1]);
}

#[test]
fn nonlocal_medium_sweep_preserves_isothermal_equilibrium_with_velocity_gradient() {
    let freq_hz = 230.538e9;
    let source = 4.2e-15;
    let expected_occ = photon_occupation(freq_hz, source);
    let transitions = [Transition {
        upper: 1,
        lower: 0,
        einstein_a: 6.91e-7,
        frequency_hz: freq_hz,
    }];
    let a_cont = 1e-14;
    let a_line = 2e-13;
    let cont = [
        ContinuumEmissivity {
            emissivity: source * a_cont,
            extinction: a_cont,
        },
        ContinuumEmissivity {
            emissivity: source * a_cont,
            extinction: a_cont,
        },
    ];
    let lines = [
        LineCoefficients {
            emissivity: source * a_line,
            absorption: a_line,
        },
        LineCoefficients {
            emissivity: source * a_line,
            absorption: a_line,
        },
    ];
    let rays = [
        CharacteristicRay {
            solid_angle: 2.0 * PI,
            v_self: 0.0,
            self_length_cm: 1e13,
            boundary: 0,
            upstream: vec![CharacteristicSegment {
                cell: 1,
                length_cm: 2e13,
                v_in: -6e4,
                v_mid: 0.0,
                v_out: 6e4,
            }],
        },
        CharacteristicRay {
            solid_angle: 2.0 * PI,
            v_self: 0.0,
            self_length_cm: 1e13,
            boundary: 0,
            upstream: Vec::new(),
        },
    ];
    let bnd = [source];
    let boundaries: [&[f64]; 1] = [&bnd];
    let vgrid = ComovingVelocityGrid::new();
    let doppler_b = [2e4, 2e4];
    let j_cont = [source];

    // Lambda iteration: J_eff = S, escape_fraction = 1.
    let lambda_medium = NonlocalMedium {
        transitions: &transitions,
        active_transitions: &[0],
        doppler_b_by_cell: &doppler_b,
        continuum_by_cell: &cont,
        line_by_cell: &lines,
        boundary_intensities: &boundaries,
        velocity_grid: &vgrid,
        use_ali: false,
    };
    let ali_li = lambda_medium.sweep_cell(0, &rays, &j_cont);
    assert_eq!(ali_li[0].escape_fraction, 1.0);
    assert!(
        (ali_li[0].effective_occupation - expected_occ).abs() < 1e-13 * expected_occ,
        "LI occupation mismatch"
    );

    // Diagonal ALI: J_eff = esc * S => effective_occupation / escape_fraction = occ(S).
    let ali_medium = NonlocalMedium {
        use_ali: true,
        ..lambda_medium
    };
    let ali = ali_medium.sweep_cell(0, &rays, &j_cont);
    assert!(ali[0].escape_fraction > 0.0 && ali[0].escape_fraction < 1.0);
    let implied_occ = ali[0].effective_occupation / ali[0].escape_fraction;
    assert!(
        (implied_occ - expected_occ).abs() < 1e-13 * expected_occ,
        "ALI equilibrium mismatch: implied={implied_occ}, expected={expected_occ}"
    );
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
