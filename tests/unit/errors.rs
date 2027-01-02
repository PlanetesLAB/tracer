use planetes_ext::types::RMatrix;
use spectre::database::lamda::LamdaData;

use tracer::excitation::ExcitationError;
use tracer::excitation::statistical_equilibrium;
use tracer::line::DopplerWidth;
use tracer::line::LineError;
use tracer::observable::ObservableError;
use tracer::observable::frequency_passband;
use tracer::radiation::RadiationError;
use tracer::radiation::TabulatedRadiationField;
use tracer::species::Species;
use tracer::species::{FrequencyConvention, SpeciesError};
use tracer::transfer::PolynomialUpwindInterpolation;
use tracer::transfer::TransferError;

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
