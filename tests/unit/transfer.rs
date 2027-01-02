use tracer::transfer::{EmissionLimit, FormalTransferMethod};

#[test]
fn formal_transfer_selector_follows_optical_depth_and_stencil() {
    assert_eq!(
        FormalTransferMethod::select(0.05, true),
        FormalTransferMethod::PiecewiseConstant
    );
    assert_eq!(
        FormalTransferMethod::select(0.3, true),
        FormalTransferMethod::Linear(EmissionLimit::Unbounded)
    );
    assert_eq!(
        FormalTransferMethod::select(5.0, false),
        FormalTransferMethod::Linear(EmissionLimit::Unbounded)
    );
    assert_eq!(
        FormalTransferMethod::select(5.0, true),
        FormalTransferMethod::Parabolic(EmissionLimit::Unattenuated)
    );
}
