#![doc(
    html_root_url = "https://docs.planeteslab.org/tracer/",
    html_logo_url = "https://raw.githubusercontent.com/PlanetesLAB/release-workflows/refs/heads/main/rustdoc-logo.jpg"
)]
#![allow(clippy::doc_markdown)]

//! Molecular and atomic excitation and line radiative transfer.

pub mod excitation;
pub mod line;
pub mod observable;
pub mod radiation;
pub mod species;
pub mod transfer;
