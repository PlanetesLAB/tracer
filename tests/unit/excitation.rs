use std::num::NonZeroUsize;

use planetes_ext::types::{RMatrix, RVector};
use spectre::database::{Energy, Level};

use tracer::excitation::statistical_equilibrium;
use tracer::excitation::{ExcitationError, ExcitationMethod, IterationMethod};

fn solve_rates(rates: &RMatrix) -> Result<RVector, ExcitationError> {
    let levels: Vec<Level> = (0..rates.nrows())
        .map(|i| Level {
            energy: Energy::from_wavenumber_cm_inv(i as f64),
            weight: 1.0,
        })
        .collect();
    statistical_equilibrium(&levels, rates, &[])
}

#[test]
fn selectors_match_benchmark_regimes() {
    assert_eq!(
        ExcitationMethod::select(100.0, 0.001),
        ExcitationMethod::Lte
    );
    assert_eq!(ExcitationMethod::select(10.0, 10.0), ExcitationMethod::Lte);
    assert_eq!(
        ExcitationMethod::select(0.1, 0.005),
        ExcitationMethod::OpticallyThin
    );
    assert_eq!(
        ExcitationMethod::select(0.1, 5.0),
        ExcitationMethod::EscapeProbability
    );

    assert_eq!(
        IterationMethod::select(0.5, 0.01),
        IterationMethod::LambdaIteration {
            ng_interval: NonZeroUsize::new(4)
        }
    );
    assert_eq!(
        IterationMethod::select(100.0, 0.01),
        IterationMethod::DiagonalAli {
            ng_interval: NonZeroUsize::new(8)
        }
    );
    assert_eq!(
        IterationMethod::select(1000.0, 1e-3),
        IterationMethod::DiagonalAli { ng_interval: None }
    );
    assert_eq!(
        IterationMethod::select(100.0, 0.01).ng_interval(),
        NonZeroUsize::new(8)
    );
}

#[test]
fn transient_level_gets_zero_and_disconnected_errors() {
    let mut rates = RMatrix::zeros((3, 3));
    rates[[0, 1]] = 2.0;
    rates[[1, 2]] = 1.0;
    rates[[2, 1]] = 3.0;
    let solved = solve_rates(&rates).unwrap();
    assert_eq!(solved[0], 0.0);
    assert!((solved[1] - 0.75).abs() < 1e-15);
    assert!((solved[2] - 0.25).abs() < 1e-15);

    let disconnected = RMatrix::zeros((2, 2));
    assert!(solve_rates(&disconnected).is_err());
}
