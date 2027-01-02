use codata::aliases::{C_CGS, H_CGS};
use planetes_ext::physics::Blackbody;
use planetes_ext::physics::photon_occupation;
use planetes_ext::types::{RMatrix, RVector};
use spectre::database::{Energy, Level};

use tracer::excitation::EscapeGeometry;
use tracer::excitation::{EscapeProbabilityWorkspace, RadiativeCoupling};
use tracer::excitation::{
    escape_probability_equilibrium, net_radiative_cooling, ng_extrapolate, statistical_equilibrium,
};
use tracer::line::DopplerWidth;

#[test]
fn reversed_trace_ladder_preserves_relative_accuracy() {
    let n = 80;
    let temperature = 15.0_f64;
    let mut rates = RMatrix::zeros((n, n));
    let energy = |idx: usize| 50.0 * f64::from(u32::try_from(n - 1 - idx).unwrap());
    let levels: Vec<Level> = (0..n)
        .map(|i| Level {
            energy: Energy::from_wavenumber_cm_inv(energy(i)),
            weight: 1.0,
        })
        .collect();
    for i in 0..n {
        for j in (i + 1)..n {
            let de = energy(i) - energy(j);
            let down = 1e-3 / f64::from(u32::try_from(j - i).unwrap()).powi(2);
            rates[[i, j]] = down;
            rates[[j, i]] = down * (-de / temperature).exp();
        }
    }
    let solved = statistical_equilibrium(&levels, &rates, &[]).unwrap();
    let mut exact: Vec<f64> = (0..n).map(|i| (-energy(i) / temperature).exp()).collect();
    let total: f64 = exact.iter().sum();
    for value in &mut exact {
        *value /= total;
    }
    for (got, expected) in solved.iter().zip(&exact) {
        assert!(*got >= 0.0);
        if *expected > 1e-290 {
            assert!((got - expected).abs() <= 1e-12 * expected);
        }
    }
}

#[test]
fn net_radiative_cooling_matches_collisional_balance_and_sign() {
    let levels = [
        Level {
            energy: Energy::from_wavenumber_cm_inv(0.0),
            weight: 1.0,
        },
        Level {
            energy: Energy::from_wavenumber_cm_inv(3.34),
            weight: 2.0,
        },
    ];
    let freq_hz = C_CGS * 3.34;
    let energy_erg = H_CGS * freq_hz;
    let rad_field = Blackbody::new(25.0);
    let lines = [RadiativeCoupling {
        upper: 1,
        lower: 0,
        einstein_a: 2e-5,
        photon_occupation: photon_occupation(freq_hz, rad_field.b_nu(freq_hz)),
    }];
    let width = DopplerWidth::from_b(2e4).unwrap();

    for (t_gas, expected_sign) in [(10.0, -1.0), (25.0, 0.0), (100.0, 1.0)] {
        let mut collisions = RMatrix::zeros((2, 2));
        let c_ul = 3e-6;
        let c_lu = c_ul * 2.0 * (-3.34 * codata::SECOND_RADIATION_CONSTANT_CGS / t_gas).exp();
        collisions[[1, 0]] = c_ul;
        collisions[[0, 1]] = c_lu;

        // Optically thin check
        let thin = statistical_equilibrium(&levels, &collisions, &lines).unwrap();
        let rad_cool =
            net_radiative_cooling(&levels, &lines, thin.as_slice().unwrap(), None).unwrap();
        let coll_cool = energy_erg * (thin[0] * c_lu - thin[1] * c_ul);
        let thin_gross = energy_erg * (thin[0] * c_lu + thin[1] * c_ul);
        assert!((rad_cool - coll_cool).abs() <= 1e-12 * thin_gross);
        if expected_sign == 0.0 {
            assert!(rad_cool.abs() <= 1e-8 * energy_erg * 2e-5);
        } else {
            assert!(rad_cool * expected_sign > 0.0);
        }

        // Trapped slab check
        let sol = escape_probability_equilibrium(
            &levels,
            &collisions,
            &lines,
            1e15,
            width,
            EscapeGeometry::PlaneParallelSlab,
        )
        .unwrap();
        let trapped_rad = net_radiative_cooling(
            &levels,
            &lines,
            sol.populations.as_slice().unwrap(),
            Some((
                sol.optical_depths.as_slice().unwrap(),
                EscapeGeometry::PlaneParallelSlab,
            )),
        )
        .unwrap();
        let collisional_rate = energy_erg * (sol.populations[0] * c_lu - sol.populations[1] * c_ul);
        let gross_rate = energy_erg * (sol.populations[0] * c_lu + sol.populations[1] * c_ul);
        assert!((trapped_rad - collisional_rate).abs() <= 1e-6 * gross_rate);
        if expected_sign == 0.0 {
            assert!(trapped_rad.abs() <= 1e-8 * energy_erg * 2e-5);
        } else {
            assert!(trapped_rad * expected_sign > 0.0);
        }

        // Warm-start workspace check: matches cold-start cooling and converges in 1 iter on small step.
        let mut ws = EscapeProbabilityWorkspace::new(2, 1);
        let mut pops = RVector::zeros(0);
        let cold_iters = ws
            .solve_warm(
                &levels,
                &collisions,
                &lines,
                1e15,
                width,
                EscapeGeometry::PlaneParallelSlab,
                &mut pops,
            )
            .unwrap();
        assert!(cold_iters >= 1);
        let warm_rad = net_radiative_cooling(
            &levels,
            &lines,
            pops.as_slice().unwrap(),
            Some((ws.optical_depths(), EscapeGeometry::PlaneParallelSlab)),
        )
        .unwrap();
        assert!((warm_rad - trapped_rad).abs() <= 1e-5 * gross_rate);

        // Re-solving from converged populations finishes in 1 solve.
        let warm_iters = ws
            .solve_warm(
                &levels,
                &collisions,
                &lines,
                1e15,
                width,
                EscapeGeometry::PlaneParallelSlab,
                &mut pops,
            )
            .unwrap();
        assert_eq!(warm_iters, 1);
    }
}

#[test]
fn ng_extrapolate_handles_single_mode_slow_decay_without_overshoot() {
    let target = [0.9996_f64, 0.0004_f64];
    let lam = 0.7_f64;
    let step = |k: i32, eps: f64| {
        let p1 = target[1] + 2e-4 * lam.powi(k) + eps;
        RVector::from_vec(vec![1.0 - p1, p1])
    };
    let x3 = vec![step(0, 0.0)];
    let x2 = vec![step(1, 1e-9)];
    let x1 = vec![step(2, -1e-9)];
    let x0 = vec![step(3, 1e-9)];
    let ext = ng_extrapolate([&x0, &x1, &x2, &x3]).expect("ng should succeed");
    let err_before = (x0[0][1] - target[1]).abs();
    let err_after = (ext[0][1] - target[1]).abs();
    assert!(
        err_after < 0.05 * err_before,
        "expected strong acceleration, got before={err_before:.3e} after={err_after:.3e}"
    );
}
