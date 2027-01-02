#![allow(clippy::cast_precision_loss)]
#![allow(clippy::float_cmp)]
#![allow(clippy::many_single_char_names)]
#![allow(clippy::too_many_lines)]

mod excitation;
mod line;
mod pipeline;
mod radiation;
mod species;
mod transfer;

pub(crate) const SYNTHETIC_LAMDA: &str = "\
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
