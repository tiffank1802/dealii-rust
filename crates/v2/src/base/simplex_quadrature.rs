#![forbid(unsafe_code)]

//! Simplex quadrature rules constructed through [`Quadrature`].
//!
//! The `DIM`-dimensional reference simplex is
//! `{xi >= 0 : sum xi <= 1}` with volume `1 / DIM!`. Every rule below is
//! derived here from the exact monomial moments
//! `∫ x^m = Π m_i! / (DIM + |m|)!` (ADR-0002):
//!
//! - degree 1: the centroid `1 / (DIM + 1)` with the full volume as weight;
//! - degree 2 in 2D: the three midpoints of the reference triangle's edges
//!   `(1/6, 1/6)`, `(2/3, 1/6)`, `(1/6, 2/3)` with weight `volume / 3`;
//! - degree 2 in 3D: four points with barycentric coordinates
//!   `((5 + 3 sqrt 5) / 20, b, b, b)` and `b = (5 - sqrt 5) / 20`, each with
//!   weight `volume / 4`;
//! - degree 2 otherwise: the centroid with weight `V (n + 1) / (n + 2)` plus
//!   every vertex with weight `V / ((n + 1)(n + 2))`, where `n = DIM` and
//!   `V` is the simplex volume.
//!
//! All rules have positive weights and sum to the reference volume; the
//! degree-2 rules are verified against the exact moments in the integration
//! tests.

use crate::base::{Point, Quadrature, Scalar};
use crate::{Result, error};

/// Volume `1 / DIM!` of the `dim`-dimensional reference simplex.
fn reference_simplex_volume(dim: usize) -> f64 {
    let mut volume = 1.0;
    for k in 2..=dim {
        volume /= k as f64;
    }
    volume
}

/// Degree-2 rule on any simplex: centroid plus vertices.
///
/// Solving `∫ 1`, `∫ lambda_i`, and `∫ lambda_i^2` for the two symmetric
/// weights gives centroid `V (n + 1) / (n + 2)` and vertex
/// `V / ((n + 1)(n + 2))`, which also matches every mixed moment
/// `∫ lambda_i lambda_j` (`i != j`).
fn generic_degree_two<const DIM: usize, T: Scalar>() -> (Vec<Point<DIM, T>>, Vec<T>) {
    let n = DIM as f64;
    let volume = reference_simplex_volume(DIM);
    let centroid_weight = volume * (n + 1.0) / (n + 2.0);
    let vertex_weight = volume / ((n + 1.0) * (n + 2.0));

    let mut points = Vec::with_capacity(DIM + 2);
    let mut weights = Vec::with_capacity(DIM + 2);
    points.push(Point([T::from_f64(1.0 / (n + 1.0)); DIM]));
    weights.push(T::from_f64(centroid_weight));
    for vertex in 0..=DIM {
        let mut coordinates = [T::zero(); DIM];
        if vertex > 0 {
            coordinates[vertex - 1] = T::one();
        }
        points.push(Point(coordinates));
        weights.push(T::from_f64(vertex_weight));
    }
    (points, weights)
}

impl<const DIM: usize, T: Scalar> Quadrature<DIM, T> {
    /// Build a quadrature rule on the `DIM`-dimensional reference simplex
    /// `{xi >= 0 : sum xi <= 1}` that is exact for polynomials of total
    /// degree `degree`.
    ///
    /// Degree 1 is the centroid rule. Degree 2 uses the three edge midpoints
    /// of the triangle, the four barycentric points of the tetrahedron, and
    /// the centroid-plus-vertices rule in other dimensions. Degrees above 2
    /// are not supported.
    ///
    /// # Errors
    ///
    /// Returns an error for `DIM == 0` or an unsupported degree.
    pub fn simplex(degree: usize) -> Result<Self> {
        if DIM == 0 {
            return Err(error("simplex quadrature requires DIM >= 1"));
        }
        let volume = reference_simplex_volume(DIM);
        // Build a `DIM`-coordinate point from the leading entries of `coords`.
        let point = |coords: &[f64]| {
            let mut values = [T::zero(); DIM];
            for (slot, &value) in values.iter_mut().zip(coords) {
                *slot = T::from_f64(value);
            }
            Point(values)
        };
        let (points, weights) = match degree {
            1 => {
                let coordinate = 1.0 / (DIM as f64 + 1.0);
                (
                    vec![Point([T::from_f64(coordinate); DIM])],
                    vec![T::from_f64(volume)],
                )
            }
            2 => match DIM {
                2 => {
                    let weight = T::from_f64(volume / 3.0);
                    (
                        vec![
                            point(&[1.0 / 6.0, 1.0 / 6.0]),
                            point(&[2.0 / 3.0, 1.0 / 6.0]),
                            point(&[1.0 / 6.0, 2.0 / 3.0]),
                        ],
                        vec![weight; 3],
                    )
                }
                3 => {
                    let a = (5.0 + 3.0 * 5.0_f64.sqrt()) / 20.0;
                    let b = (5.0 - 5.0_f64.sqrt()) / 20.0;
                    let weight = T::from_f64(volume / 4.0);
                    let mut points = Vec::with_capacity(4);
                    // Barycentric (a, b, b, b) with `a` on vertex 0 is
                    // Cartesian (b, b, b); moving `a` to vertex i sets
                    // coordinate i - 1.
                    for special in 0..=DIM {
                        let mut coordinates = [b; DIM];
                        if special > 0 {
                            coordinates[special - 1] = a;
                        }
                        points.push(point(&coordinates));
                    }
                    (points, vec![weight; 4])
                }
                _ => generic_degree_two::<DIM, T>(),
            },
            _ => return Err(error("simplex quadrature supports degree 1 and 2 only")),
        };
        Self::new(points, weights)
    }
}
